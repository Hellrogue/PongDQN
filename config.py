from DQN.dqn import DQNAgent
from DQN.rainbow import DQNAgent as RainbowAgent

AGENT = {
    'DQN': DQNAgent,
    'Rainbow': RainbowAgent,
}