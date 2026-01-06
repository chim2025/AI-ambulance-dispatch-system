# ============================================================
# FILE: training/train_utils.py
# ============================================================

import numpy as np
import logging
from typing import Dict, List
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def train_agent(env, agent, episodes=1000, eval_freq=10):
    """
    Generic training loop for RL agents
    
    Args:
        env: Environment instance
        agent: Agent instance (DQN or PPO)
        episodes: Number of episodes
        eval_freq: Evaluation frequency
    
    Returns:
        training_metrics
    """
    metrics = {
        'episode_rewards': [],
        'episode_lengths': [],
        'avg_response_times': []
    }
    
    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        # Generate initial emergencies
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            # Periodic emergency generation
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            # Select action based on agent type
            if hasattr(agent, 'select_action'):
                # DQN-style
                action = agent.select_action(state, explore=True)
                next_state, reward, done, info = env.step(action)
                agent.store_transition(state, action, reward, next_state, done)
                loss = agent.train_step()
            else:
                # PPO-style
                action, log_prob, value = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                agent.store_transition(state, action, log_prob, reward, value, done)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        # PPO updates at end of episode
        if hasattr(agent, 'update') and not hasattr(agent, 'train_step'):
            agent.update()
        
        # Update target network for DQN
        if hasattr(agent, 'update_target_network'):
            if episode % agent.target_update_freq == 0:
                agent.update_target_network()
        
        # Record metrics
        metrics['episode_rewards'].append(episode_reward)
        metrics['episode_lengths'].append(episode_length)
        
        stats = env.get_statistics()
        metrics['avg_response_times'].append(stats.get('avg_response_time', 0))
        
        # Logging
        if episode % 10 == 0:
            logger.info(
                f"Episode {episode}/{episodes} | "
                f"Reward: {episode_reward:.2f} | "
                f"Length: {episode_length} | "
                f"Avg Response Time: {stats.get('avg_response_time', 0):.2f}s"
            )
        
        # Evaluation
        if episode % eval_freq == 0 and episode > 0:
            eval_metrics = evaluate_agent(agent, env, num_episodes=5)
            logger.info(
                f"Evaluation | "
                f"Avg Reward: {eval_metrics['avg_reward']:.2f} | "
                f"Avg Response Time: {eval_metrics['avg_response_time']:.2f}s"
            )
    
    return metrics


def evaluate_agent(agent, env, num_episodes=10):
    """
    Evaluate agent performance
    
    Returns:
        Dict with evaluation metrics
    """
    total_rewards = []
    total_response_times = []
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        # Generate emergencies
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            # Select action without exploration
            if hasattr(agent, 'select_action'):
                action = agent.select_action(state, explore=False)
            else:
                action, _, _ = agent.select_action(state)
            
            state, reward, done, info = env.step(action)
            episode_reward += reward
        
        total_rewards.append(episode_reward)
        stats = env.get_statistics()
        total_response_times.append(stats.get('avg_response_time', 0))
    
    return {
        'avg_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'avg_response_time': np.mean(total_response_times),
        'std_response_time': np.std(total_response_times)
    }


def plot_training_progress(metrics: Dict, save_path: str = None):
    """Plot training progress"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    episodes = range(len(metrics['episode_rewards']))
    
    # Episode rewards
    axes[0, 0].plot(episodes, metrics['episode_rewards'])
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].grid(True)
    
    # Episode lengths
    axes[0, 1].plot(episodes, metrics['episode_lengths'])
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Length')
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].grid(True)
    
    # Response times
    axes[1, 0].plot(episodes, metrics['avg_response_times'])
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Response Time (s)')
    axes[1, 0].set_title('Average Response Time')
    axes[1, 0].grid(True)
    
    # Moving average of rewards
    window = 50
    if len(metrics['episode_rewards']) >= window:
        moving_avg = np.convolve(
            metrics['episode_rewards'],
            np.ones(window) / window,
            mode='valid'
        )
        axes[1, 1].plot(range(window-1, len(episodes)), moving_avg)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].set_title(f'Moving Average Reward (window={window})')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training plot saved to {save_path}")
    
    plt.close()


