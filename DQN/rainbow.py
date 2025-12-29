
# [Role A & B & C Combined Implementation]
# 这个文件集成了小组不同角色的工作成果：
# - Role A (Model Architect): Dueling Network, Noisy Nets
# - Role B (Algorithm Strategist): Double DQN, Loss Calculation
# - Role C (Data Engineer): PER Integration
# -----------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
import math # [Role A] For NoisyLinear
from collections import namedtuple, deque
from utils.process_obs_tool import ObsProcessTool
from utils.per_memory import PrioritizedReplayBuffer  # [Role C] 引入优先经验回放

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# [Role A - Model Architect]
# 新增 NoisyLinear 层
# 作用：引入参数化噪声，替代 Epsilon-Greedy 策略进行自动探索
class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.4):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))
    
    def _scale_noise(self, size):
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())
    
    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def forward(self, input):
        if self.training:
            return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon,
                            self.bias_mu + self.bias_sigma * self.bias_epsilon)
        else:
            return F.linear(input, self.weight_mu, self.bias_mu)

# [Role A - Model Architect]
# 改造 DQN 网络结构 -> Dueling Noisy DQN
# 1. 使用 NoisyLinear 替代 Linear
# 2. 实现 Dueling 结构：分开 Value 和 Advantage 流
class DQN(nn.Module):
    def __init__(self, state_size, action_size, skip_frame=4, horizon=4, clip=False, left=False):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(state_size[0], 32, 8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, 3, stride=1)

        fc_input_dims = self.calculate_conv_output_dims(state_size)

        # [Role A] Dueling Network Architecture
        # 分离出 Value 流和 Advantage 流
        # Common Feature Layer
        self.fc_common = NoisyLinear(fc_input_dims, 512)
        
        # Value Stream
        self.fc_value = NoisyLinear(512, 1)
        
        # Advantage Stream
        self.fc_advantage = NoisyLinear(512, action_size)

        self.obs_process_tool = ObsProcessTool(skip_frame=skip_frame, horizon=horizon, clip=clip, flip=left)
        self.pre_action = 2

    def calculate_conv_output_dims(self, input_dims):
        state = torch.zeros(1, *input_dims)
        dims = self.conv1(state)
        dims = self.conv2(dims)
        dims = self.conv3(dims)
        return int(np.prod(dims.size()))

    def forward(self, state):
        layer = F.relu(self.conv1(state))
        layer = F.relu(self.conv2(layer))
        layer = F.relu(self.conv3(layer))
        layer = layer.view(layer.size()[0], -1)
        
        # [Role A] Dueling Forward Pass
        feat = F.relu(self.fc_common(layer))
        
        value = self.fc_value(feat)
        advantage = self.fc_advantage(feat)
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_val = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_val
    
    def reset_noise(self):
        # [Role A] 重置噪声
        self.fc_common.reset_noise()
        self.fc_value.reset_noise()
        self.fc_advantage.reset_noise()
    
    def act(self, obs):
        code, state = self.obs_process_tool.process(obs)
        if code == -1:
            return self.pre_action
        else:
            state = torch.from_numpy(np.float32(state)).unsqueeze(0).to(device)
            q_val = self.forward(state)
            act = q_val.max(1)[1].item()
            self.pre_action = act
            return act


# 定义代理类
class DQNAgent:
    def __init__(self, state_size, action_size, batch_size=64, gamma=0.99, lr=0.0001, memory_size=20000, skip_frame=4, horizon=4, clip=False, left=False):
        self.state_size = state_size
        self.action_size = action_size
        self.batch_size = batch_size
        self.gamma = gamma
        self.lr = lr

        self.dqn_net = DQN(self.state_size, self.action_size, skip_frame=skip_frame, horizon=horizon, clip=clip, left=left).to(device)
        self.target_net = DQN(self.state_size, self.action_size, skip_frame=skip_frame, horizon=horizon, clip=clip, left=left).to(device)
        self.optimizer = optim.Adam(self.dqn_net.parameters(), lr=self.lr)

        # [Role C - Data Engineer]
        # 使用 PrioritizedReplayBuffer 替代 deque
        self.memory = PrioritizedReplayBuffer(memory_size)

        # [Role A] Noisy Net 不需要 epsilon，但为了兼容外部调用保留变量名为 0
        self.epsilon_max = 0.0
        self.epsilon_min = 0.0
        self.epsilon_decay = 0.0

    def select_action(self, state, eps):
        # [Role A] 移除 Epsilon-Greedy，完全依赖 Noisy Nets 进行探索
        # 这里的 eps 参数将被忽略
        self.dqn_net.eval()
        # 既然是 Noisy Net，每次 forward 都会自动带有噪声
        code, state_processed = self.dqn_net.obs_process_tool.process(state)
        
        if code == -1:
            act = self.dqn_net.pre_action
        else:
            state_tensor = torch.from_numpy(np.float32(state_processed)).unsqueeze(0).to(device)
            with torch.no_grad():
                q_val = self.dqn_net(state_tensor)
                act = q_val.max(1)[1].item()
            self.dqn_net.pre_action = act
        return act

    def memory_push(self, state, action, next_state, reward, done):
        # [Role C] PER 添加数据需要计算初始优先级
        # 这里我们在加入时给一个最大的优先级，保证它至少被采样一次
        # 实际可以在这里计算一次 TD-error，但为了效率通常直接给 max
        
        # 需要预处理一下 state 因为 PER 存储的是处理后的
        # 但注意：外部传入的 state 通常是原始 obs 还是处理后的？
        # 看原代码逻辑，memory_push 是在 batch 处理完后调用的，传入的已经是处理后的了
        # 原代码：agent_1.memory_push(agent_1.dqn_net.obs_process_tool.pre_obs, ...)
        
        # 初始 error 设为 1.0 (或者当前树的最大值)
        max_p = np.max(self.memory.tree.tree[-self.memory.tree.capacity:]) 
        if max_p == 0: max_p = 1.0
        
        self.memory.add(max_p, (state, action, next_state, reward, done))

    def memory_sample(self, batch_size):
        # [Role C] PER 采样，返回样本、索引和权重
        batch, idxs, weights = self.memory.sample(batch_size)
        
        states, actions, next_states, rewards, dones = zip(*batch)
        
        return (np.array(states), np.array(actions), np.array(next_states),
                np.array(rewards, dtype=np.float32), np.array(dones, dtype=np.uint8),
                np.array(idxs), np.array(weights, dtype=np.float32))

    def update(self, step):
        if len(self.memory) < self.batch_size:
            return None

        self.dqn_net.train()
        # [Role A] 训练前重置噪声（可选，通常每个 batch 重置一次）
        self.dqn_net.reset_noise()
        self.target_net.reset_noise()
        
        self.update_target_net(step)

        self.optimizer.zero_grad()

        # [Role C] 采样带权重的数据
        states, actions, next_states, rewards, dones, idxs, weights = self.memory_sample(self.batch_size)

        states = torch.from_numpy(np.float32(states)).to(device)
        actions = torch.from_numpy(actions).to(device)
        next_states = torch.from_numpy(np.float32(next_states)).to(device)
        rewards = torch.from_numpy(rewards).to(device)
        dones = torch.from_numpy(dones).to(device)
        weights = torch.from_numpy(weights).to(device) # Importance Sampling Weights

        q_vals = self.dqn_net(states)
        nxt_q_vals = self.target_net(next_states)
        
        # [Role B - Algorithm Strategist]
        # Double DQN 实现:
        # 1. 使用当前网络 (dqn_net) 选择动作
        # 2. 使用目标网络 (target_net) 评估该动作的价值
        
        # 1. Select Action using Online Network
        online_nxt_q_vals = self.dqn_net(next_states)
        online_nxt_actions = online_nxt_q_vals.max(1)[1]
        
        # 2. Evaluate Action using Target Network
        # gather 对应动作的 Q 值
        nxt_q_val = nxt_q_vals.gather(1, online_nxt_actions.unsqueeze(-1)).squeeze(-1)

        if actions.dtype != torch.int64:
            actions = actions.long()

        q_val = q_vals.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        exp_q_val = rewards + self.gamma * nxt_q_val * (1 - dones)

        # [Role B & C] Loss 计算
        # 使用 Importance Sampling Weights 加权 Loss
        td_error = q_val - exp_q_val.detach()
        loss = (td_error.pow(2) * weights).mean()
        
        loss.backward()
        self.optimizer.step()
        
        # [Role C] 更新 PER 中的优先级 (Tree Priorities)
        new_priorities = np.abs(td_error.detach().cpu().numpy()) + 1e-5
        for i in range(self.batch_size):
            self.memory.update(idxs[i], new_priorities[i])
            
        return loss.item()


    def save_model(self, episode, path):
        torch.save(self.dqn_net.state_dict(), os.path.join(path, 'eval_checkpoint_{}.pth'.format(episode)))
        torch.save(self.target_net.state_dict(), os.path.join(path, 'target_checkpoint_{}.pth'.format(episode)))

    def load_model(self, episode, path):
        self.dqn_net.load_state_dict(torch.load(os.path.join(path, 'eval_checkpoint_{}.pth'.format(episode))))
        self.target_net.load_state_dict(torch.load(os.path.join(path, 'target_checkpoint_{}.pth'.format(episode))))

    def update_target_net(self, step):
        if step % 1000 == 0:
            self.target_net.load_state_dict(self.dqn_net.state_dict())

    def update_epsilon(self, step):
        # [Role A] Noisy Net 模式下，不需要 Epsilon
        return 0.0
    
    def reset(self):
        self.dqn_net.obs_process_tool.reset()
        self.target_net.obs_process_tool.reset()