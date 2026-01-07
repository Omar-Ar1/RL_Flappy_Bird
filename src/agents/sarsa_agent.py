import numpy as np
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional
from src.agents.base_agent import BaseAgent

class SarsaLambdaAgent(BaseAgent):
    """SARSA(lambda) Agent with eligibility traces."""

    def __init__(self, env: Any, config: Dict[str, Any]):
        super().__init__(env, config)
        self.Q = defaultdict(lambda: np.zeros(self.n_actions))
        self.eligibility_traces = defaultdict(lambda: np.zeros(self.n_actions))

        # Training parameters from config
        self.n_episodes = config.get("n_episodes", 1000)
        self.epsilon = config.get("epsilon", 0.1)
        self.gamma = config.get("gamma", 0.99)
        self.lambda_param = config.get("lambda_param", 0.9)
        self.alpha = config.get("alpha", 1e-3)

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

    def generate_episode(self, epsilon: float) -> Tuple[List[Tuple[Any, int, float, Any, int]], float, int]:
        episode = []
        state, info = self.env.reset()
        done = False
        total_reward = 0
        score = info.get("score", 0)

        action = self.act(state, epsilon)

        while not done:
            next_state, reward, done, _, info = self.env.step(action)
            next_action = self.act(next_state, epsilon)
            episode.append((state, action, reward, next_state, next_action))

            state, action = next_state, next_action
            total_reward += reward
            score = info.get("score", score)

        return episode, total_reward, score

    def update_q_sarsa_lambda(self, episode: List[Tuple[Any, int, float, Any, int]]) -> None:
        for state, action, reward, next_state, next_action in reversed(episode):
            state_key = tuple(state) if isinstance(state, np.ndarray) else state
            next_state_key = tuple(next_state) if isinstance(next_state, np.ndarray) else next_state
            
            td_target = reward + self.gamma * self.Q[next_state_key][next_action]
            td_error = td_target - self.Q[state_key][action]

            self.eligibility_traces[state_key][action] += 1

            for s in self.Q:
                self.Q[s] += self.alpha * td_error * self.eligibility_traces[s]

            for s in self.eligibility_traces:
                self.eligibility_traces[s] *= self.gamma * self.lambda_param

    def get_value_function_magnitude(self) -> float:
        total_magnitude = 0
        for state in self.Q:
            total_magnitude += np.sum(np.abs(self.Q[state]))
        return float(total_magnitude)

    def train(self) -> None:
        for _ in range(self.n_episodes):
            self.eligibility_traces = defaultdict(lambda: np.zeros(self.n_actions))
            
            episode_data, total_reward, score = self.generate_episode(self.epsilon)
            self.update_q_sarsa_lambda(episode_data)
            
            self.rewards_per_episode.append(total_reward)
            self.scores_per_episode.append(score)
            self.value_function_changes.append(self.get_value_function_magnitude())

    def save(self, path: str) -> None:
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(dict(self.Q), f)

    def load(self, path: str) -> None:
        import pickle
        with open(path, 'rb') as f:
            self.Q.update(pickle.load(f))
