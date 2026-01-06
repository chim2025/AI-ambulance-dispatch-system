# ============================================================
# FILE: evaluation/benchmark.py
# ============================================================

import sys
import time
from pathlib import Path
import numpy as np
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl_agents.dqn_agent import DQNAgent
from src.rl_agents.ppo_agent import PPOAgent
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.environment.city_graph import create_city_graph
from src.utils.logger import setup_logger

logger = logging.getLogger(__name__)


class BaselineDispatcher:
    """Baseline dispatcher using simple rules"""
    
    def __init__(self, strategy='nearest'):
        """
        Args:
            strategy: 'nearest', 'random', or 'round_robin'
        """
        self.strategy = strategy
        self.last_ambulance = 0
    
    def select_ambulance(self, state, ambulances):
        """Select ambulance based on strategy"""
        available = [i for i, amb in enumerate(ambulances) 
                    if amb['status'] == 'available']
        
        if not available:
            return 0  # Fallback
        
        if self.strategy == 'random':
            return np.random.choice(available)
        
        elif self.strategy == 'nearest':
            # Simple: choose first available (would need distance calc for real)
            return available[0]
        
        elif self.strategy == 'round_robin':
            # Round robin through available ambulances
            while self.last_ambulance not in available:
                self.last_ambulance = (self.last_ambulance + 1) % len(ambulances)
            
            chosen = self.last_ambulance
            self.last_ambulance = (self.last_ambulance + 1) % len(ambulances)
            return chosen
        
        return available[0]


def benchmark_baseline(strategy='nearest', num_episodes=100):
    """Benchmark baseline dispatcher"""
    logger.info(f"Benchmarking baseline ({strategy}) dispatcher...")
    
    graph = create_city_graph()
    env = AmbulanceDispatchEnvironment(graph)
    dispatcher = BaselineDispatcher(strategy=strategy)
    
    results = {
        'episode_rewards': [],
        'response_times': [],
        'dispatches_completed': []
    }
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        # Generate initial emergencies
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            # Baseline action selection
            action = dispatcher.select_ambulance(state, env.ambulances)
            
            state, reward, done, info = env.step(action)
            episode_reward += reward
        
        stats = env.get_statistics()
        results['episode_rewards'].append(episode_reward)
        results['response_times'].append(stats.get('avg_response_time', 0))
        results['dispatches_completed'].append(stats.get('completed_dispatches', 0))
    
    summary = {
        'avg_reward': np.mean(results['episode_rewards']),
        'avg_response_time': np.mean(results['response_times']),
        'avg_dispatches': np.mean(results['dispatches_completed'])
    }
    
    logger.info(f"Baseline ({strategy}) Results:")
    logger.info(f"  Avg Reward: {summary['avg_reward']:.2f}")
    logger.info(f"  Avg Response Time: {summary['avg_response_time']:.2f}s")
    
    return summary, results


def benchmark_all(num_episodes=100):
    """Benchmark all methods"""
    logger.info("Running comprehensive benchmark...")
    
    results = {}
    
    # Baseline methods
    for strategy in ['nearest', 'random', 'round_robin']:
        summary, _ = benchmark_baseline(strategy, num_episodes)
        results[f'baseline_{strategy}'] = summary
    
    # RL agents (if available)
    try:
        from evaluation.evaluate_models import evaluate_rl_agent
        
        # DQN
        try:
            summary, _ = evaluate_rl_agent('dqn', num_episodes=num_episodes)
            results['dqn'] = summary
        except:
            logger.warning("DQN model not found")
        
        # PPO
        try:
            summary, _ = evaluate_rl_agent('ppo', num_episodes=num_episodes)
            results['ppo'] = summary
        except:
            logger.warning("PPO model not found")
    except:
        logger.warning("Could not evaluate RL agents")
    
    # Create comparison table
    import pandas as pd
    df = pd.DataFrame(results).T
    
    logger.info("\n" + "="*70)
    logger.info("BENCHMARK RESULTS")
    logger.info("="*70)
    logger.info(df.to_string())
    logger.info("="*70)
    
    # Save results
    df.to_csv('logs/benchmark_results.csv')
    logger.info("\nResults saved to logs/benchmark_results.csv")
    
    return df


def performance_profiling(agent, env, num_episodes=10):
    """Profile agent performance"""
    logger.info("Profiling agent performance...")
    
    total_time = 0
    action_times = []
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        
        env.generate_emergency()
        
        while not done:
            # Time action selection
            start = time.time()
            
            if isinstance(agent, DQNAgent):
                action = agent.select_action(state, explore=False)
            else:
                action, _, _ = agent.select_action(state)
            
            action_time = time.time() - start
            action_times.append(action_time)
            
            state, reward, done, info = env.step(action)
            total_time += action_time
    
    logger.info(f"\nPerformance Profiling:")
    logger.info(f"  Total Time: {total_time:.4f}s")
    logger.info(f"  Avg Action Time: {np.mean(action_times)*1000:.2f}ms")
    logger.info(f"  Max Action Time: {np.max(action_times)*1000:.2f}ms")
    logger.info(f"  Min Action Time: {np.min(action_times)*1000:.2f}ms")
    
    return {
        'total_time': total_time,
        'avg_action_time': np.mean(action_times),
        'max_action_time': np.max(action_times),
        'min_action_time': np.min(action_times)
    }

