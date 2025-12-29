
# [Role C - Data Engineer]
# 负责模块：数据与存储 (PER Implementation)
# 职责：实现优先经验回放 (Prioritized Experience Replay) 及其底层数据结构 SumTree
# -----------------------------------------------------------------------------

import numpy as np
import random

class SumTree:
    """
    [Role C] SumTree 数据结构
    用于高效存储和采样优先级 (O(log N))
    """
    def __init__(self, capacity):
        self.capacity = capacity
        # 树的节点数 = 2 * capacity - 1
        self.tree = np.zeros(2 * capacity - 1)
        # 数据存储区
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    # 更新叶子节点优先级，并向上传播更新
    def update(self, idx, p):
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    # 向上传播变化
    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    # 添加数据
    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)

        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        
        if self.n_entries < self.capacity:
            self.n_entries += 1

    # 获取总优先级
    def total(self):
        return self.tree[0]

    # 根据数值 s 检索叶子节点
    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[dataIdx])

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

class PrioritizedReplayBuffer:
    """
    [Role C] 优先经验回放池
    替代传统的 deque，支持基于优先级的采样
    """
    def __init__(self, capacity, alpha=0.6):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha  # 优先级程度 (0 = uniform, 1 = full priority)
        self.epsilon = 0.01 # 防止优先级为 0

    def add(self, error, sample):
        p = (np.abs(error) + self.epsilon) ** self.alpha
        self.tree.add(p, sample)

    def sample(self, n, beta=0.4):
        batch = []
        idxs = []
        segment = self.tree.total() / n
        priorities = []

        for i in range(n):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            (idx, p, data) = self.tree.get(s)
            
            priorities.append(p)
            batch.append(data)
            idxs.append(idx)

        sampling_probabilities = np.array(priorities) / self.tree.total()
        is_weight = np.power(self.tree.n_entries * sampling_probabilities, -beta)
        is_weight /= is_weight.max()

        return batch, idxs, is_weight

    def update(self, idx, error):
        p = (np.abs(error) + self.epsilon) ** self.alpha
        self.tree.update(idx, p)

    def __len__(self):
        return self.tree.n_entries
