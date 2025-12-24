import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_training_metrics(metrics, save_path):
    """Plot training metrics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Metrics', fontsize=16)
    
    # Plot rewards
    axes[0, 0].plot(metrics.episode_metrics['episode'], 
                    metrics.episode_metrics['reward'])
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Episode Reward')
    axes[0, 0].grid(True)
    
    # Plot loss
    axes[0, 1].plot(metrics.episode_metrics['episode'], 
                    metrics.episode_metrics['loss'])
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Loss')
    axes[0, 1].grid(True)
    
    # Plot response time
    axes[1, 0].plot(metrics.episode_metrics['episode'], 
                    metrics.episode_metrics['avg_response_time'])
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Response Time (s)')
    axes[1, 0].set_title('Average Response Time')
    axes[1, 0].grid(True)
    
    # Plot epsilon (if available)
    if any(e > 0 for e in metrics.episode_metrics['epsilon']):
        axes[1, 1].plot(metrics.episode_metrics['episode'], 
                       metrics.episode_metrics['epsilon'])
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].set_title('Exploration Rate')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    # Create directory if it doesn't exist
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_comparison(baseline_metrics, rl_metrics, save_path):
    """Compare baseline and RL agent performance"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Response time comparison
    axes[0].bar(['Baseline', 'RL Agent'], 
                [baseline_metrics['avg_response_time'], 
                 rl_metrics['avg_response_time']])
    axes[0].set_ylabel('Average Response Time (s)')
    axes[0].set_title('Response Time Comparison')
    axes[0].grid(True, axis='y')
    
    # Reward comparison
    axes[1].bar(['Baseline', 'RL Agent'], 
                [baseline_metrics['avg_reward'], 
                 rl_metrics['avg_reward']])
    axes[1].set_ylabel('Average Reward')
    axes[1].set_title('Performance Comparison')
    axes[1].grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
