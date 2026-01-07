from abc import ABC, abstractmethod
import numpy as np
from typing import Any, Dict, List, Tuple

class BaseAgent(ABC):
    """Abstract base class for all RL agents."""

    def __init__(self, env: Any, config: Dict[str, Any]):
        self.env = env
        self.config = config
        self.n_actions = len(env.action_space_lut)
        
    @abstractmethod
    def train(self, **kwargs: Any) -> None:
        pass

    @abstractmethod
    def act(self, state: Any, epsilon: float = 0.0) -> int:
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        pass
