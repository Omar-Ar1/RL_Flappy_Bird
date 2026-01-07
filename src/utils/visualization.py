import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional
from scipy.interpolate import griddata

def _save_or_show(save_path: Optional[str] = None):
    """Helper to save or show the current plot."""
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
        plt.close()
    else:
        plt.show()

def plot_value_function(Q: Dict[tuple, np.ndarray], agent_name: str = 'Agent', save_path: Optional[str] = None):
    """Plots the 3D surface of the value function V(s)."""
    V = {state: max(actions) for state, actions in Q.items()}
    states = list(V.keys())
    values = list(V.values())
    
    if not states:
        print("No states to plot.")
        return

    x_coords = [state[0] for state in states]
    y_coords = [state[1] for state in states]
    
    x_grid = np.linspace(min(x_coords), max(x_coords), 30)
    y_grid = np.linspace(min(y_coords), max(y_coords), 30)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
    
    z_mesh = griddata((x_coords, y_coords), values, (x_mesh, y_mesh), method='cubic')
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(x_mesh, y_mesh, z_mesh, cmap='plasma', edgecolor='none', alpha=0.9)
    
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_zlabel('Value Function V(s)')
    ax.set_title(f'3D Surface Plot of Value Function V(s) for {agent_name}')
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    ax.view_init(elev=30, azim=45)
    plt.tight_layout()
    _save_or_show(save_path)

def plot_action_map(Q: Dict[tuple, np.ndarray], agent_name: str = 'Agent', save_path: Optional[str] = None):
    """Plots the action map grid based on Q-values."""
    all_x = [state[0] for state in Q.keys()]
    all_y = [state[1] for state in Q.keys()]
    if not all_x:
        print("No states to plot.")
        return
        
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    
    x_offset, y_offset = -min_x, -min_y
    grid_width, grid_height = max_x - min_x + 1, max_y - min_y + 1
    
    grid = np.full((grid_height, grid_width), 2)  # Default: unvisited
    
    for (x, y), q_values in Q.items():
        grid[y + y_offset, x + x_offset] = 1 if q_values[1] > q_values[0] else 0
    
    plt.figure(figsize=(12, 8))
    surf = plt.imshow(grid, cmap=plt.get_cmap('Paired', 3), vmin=-1, vmax=1, extent=[min_x, max_x, min_y, max_y])
    plt.title(f'Action Map for {agent_name}')
    plt.xlabel('Width (Shifted)')
    plt.ylabel('Height (Shifted)')
    plt.grid(color='white', linestyle='--', linewidth=0.5)
    cbar = plt.colorbar(surf, ticks=[-1, 0, 1])
    cbar.ax.set_yticklabels(['NOT VISITED', '0 (IDLE)', '1 (FLAP)'])
    _save_or_show(save_path)

def plot_metrics(rewards: List[float], scores: List[int], val_changes: List[float], parameter: str = '', save_path: Optional[str] = None):
    """Plots training metrics (rewards, scores, convergence)."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    axes[0].plot(rewards, color='blue')
    axes[0].set_title('Total Reward per Episode')
    axes[1].plot(val_changes, color='green')
    axes[1].set_title('Convergence Metric')
    axes[2].plot(scores, color='red')
    axes[2].set_title('Score per Episode')
    
    if parameter:
        fig.suptitle(f'Training Metrics for {parameter}', fontsize=16, y=1.02)
    plt.tight_layout()
    _save_or_show(save_path)
