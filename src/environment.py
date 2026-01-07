import gymnasium as gym
import text_flappy_bird_gym
from typing import Any, Dict

def create_env(config: Dict[str, Any]) -> Any:
    """Initializes the TextFlappyBird environment with given parameters."""
    height = config.get("height", 15)
    width = config.get("width", 20)
    pipe_gap = config.get("pipe_gap", 4)
    return gym.make('TextFlappyBird-v0', height=height, width=width, pipe_gap=pipe_gap)
