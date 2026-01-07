import yaml
import argparse
import numpy as np
from src.environment import create_env
from src.agents.mc_agent import MCAgent
from src.agents.sarsa_agent import SarsaLambdaAgent

def evaluate_agent(agent, env, n_eval_episodes=100):
    total_rewards = []
    total_scores = []
    
    for _ in range(n_eval_episodes):
        _, total_reward, score = agent.generate_episode(epsilon=0.0)
        total_rewards.append(total_reward)
        total_scores.append(score)
    
    return np.mean(total_rewards), np.mean(total_scores)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Flappy Bird RL Agent")
    parser.add_argument("--config", type=str, default="config/default_config.yaml", help="Path to config file")
    parser.add_argument("--model", type=str, help="Path to loaded model pkl file")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    model_path = args.model if args.model else config['save_path']

    print(f"Initializing environment for evaluation...")
    env = create_env(config)
    
    if config['agent_type'] == "mc":
        agent = MCAgent(env, config)
    else:
        agent = SarsaLambdaAgent(env, config)

    print(f"Loading model from {model_path}...")
    agent.load(model_path)

    print("Starting evaluation...")
    avg_reward, avg_score = evaluate_agent(agent, env)
    
    print("--- Evaluation Results ---")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Score: {avg_score:.2f}")

if __name__ == "__main__":
    main()
