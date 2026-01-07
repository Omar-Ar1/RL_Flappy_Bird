import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional
from src.agents.base_agent import BaseAgent

class MCAgent(BaseAgent):
    """Monte Carlo Agent for Reinforcement Learning."""

    def __init__(self, env: Any, config: Dict[str, Any]):
        super().__init__(env, config)
        self.Q = defaultdict(lambda: np.zeros(self.n_actions))
        self.returns_count = defaultdict(lambda: np.zeros(self.n_actions))
        
        # Training parameters from config
        self.n_episodes = config.get("n_episodes", 1000)
        self.epsilon = config.get("epsilon", 0.1)
        self.gamma = config.get("gamma", 0.99)
        self.convergence_threshold = config.get("convergence_threshold", 1e-5)

        # Metrics for tracking
        self.rewards_per_episode = []
        self.scores_per_episode = []
        self.value_function_changes = []

    def act(self, state: Any, epsilon: Optional[float] = None) -> int:
        if epsilon is None:
            epsilon = self.epsilon
            
        if np.random.rand() < epsilon:
            return self.env.action_space.sample()
        return int(np.argmax(self.Q[state]))

    def generate_episode(self, epsilon: float) -> Tuple[List[Tuple[Any, int, float]], float, int]:
        episode = []
        state, info = self.env.reset()
        done = False
        total_reward = 0
        score = info.get("score", 0)

        while not done:
            action = self.act(state, epsilon)
            next_state, reward, done, _, info = self.env.step(action)
            episode.append((state, action, reward))
            state = next_state
            total_reward += reward
            score = info.get("score", score)

        return episode, total_reward, score

    def update_q_mc(self, episode: List[Tuple[Any, int, float]]) -> None:
        G = 0
        visited = set()
        for state, action, reward in reversed(episode):
            G = reward + self.gamma * G
            state_tuple = tuple(state) if isinstance(state, np.ndarray) else state
            if (state_tuple, action) not in visited:
                visited.add((state_tuple, action))
                self.returns_count[state_tuple][action] += 1
                self.Q[state_tuple][action] += (G - self.Q[state_tuple][action]) / self.returns_count[state_tuple][action]

    def get_value_function_change(self, prev_Q: Dict) -> float:
        total_change = 0
        for state in self.Q:
            if state in prev_Q:
                total_change += np.sum(np.abs(self.Q[state] - prev_Q[state]))
            else:
                total_change += np.sum(np.abs(self.Q[state]))
        return float(total_change)

    def train(self) -> None:
        prev_Q = {}
        for _ in range(self.n_episodes):
            episode_data, total_reward, score = self.generate_episode(self.epsilon)
            self.update_q_mc(episode_data)
            
            self.rewards_per_episode.append(total_reward)
            self.scores_per_episode.append(score)
            
            val_change = self.get_value_function_change(prev_Q)
            self.value_function_changes.append(val_change)
            
            prev_Q = {k: v.copy() for k, v in self.Q.items()}

    def save(self, path: str) -> None:
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(dict(self.Q), f)

    def load(self, path: str) -> None:
        import pickle
        with open(path, 'rb') as f:
            self.Q.update(pickle.load(f))
