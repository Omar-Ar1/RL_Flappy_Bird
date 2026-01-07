import os
import yaml
import argparse
from src.environment import create_env
from src.agents.mc_agent import MCAgent
from src.agents.sarsa_agent import SarsaLambdaAgent
from src.utils.visualization import plot_metrics, plot_value_function, plot_action_map

def main():
    parser = argparse.ArgumentParser(description="Train Flappy Bird RL Agent")
    parser.add_argument("--config", type=str, default="config/default_config.yaml", help="Path to config file")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    print(f"Initializing environment and {config['agent_type']} agent...")
    env = create_env(config)
    
    if config['agent_type'] == "mc":
        agent = MCAgent(env, config)
    else:
        agent = SarsaLambdaAgent(env, config)

    print("Starting training...")
    agent.train()
    print("Training complete.")

    # Save the model
    os.makedirs(os.path.dirname(config['save_path']), exist_ok=True)
    agent.save(config['save_path'])
    print(f"Model saved to {config['save_path']}")

    if config.get('plot_results', False):
        print("Generating and saving plots...")
        results_dir = config.get('results_dir', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        agent_name = config['agent_type']
        plot_metrics(agent.rewards_per_episode, agent.scores_per_episode, agent.value_function_changes, 
                     f"{agent_name} agent", save_path=os.path.join(results_dir, f"{agent_name}_metrics.png"))
        plot_value_function(agent.Q, agent_name, save_path=os.path.join(results_dir, f"{agent_name}_value_function.png"))
        plot_action_map(agent.Q, agent_name, save_path=os.path.join(results_dir, f"{agent_name}_action_map.png"))

if __name__ == "__main__":
    main()
