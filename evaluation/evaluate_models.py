# ============================================================
# FILE: evaluation/evaluate_models.py
# ============================================================

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_models.severity_classifier import SeverityClassifier
from src.rl_agents.dqn_agent import DQNAgent
from src.rl_agents.ppo_agent import PPOAgent
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.environment.city_graph import create_city_graph
from src.utils.logger import setup_logger

logger = logging.getLogger(__name__)


def evaluate_severity_classifier(model_path='models/saved_models/severity_classifier.pkl',
                                 test_data_path='data/processed/test_data.csv'):
    """Evaluate severity classification model"""
    logger.info("Evaluating severity classifier...")
    
    # Load model
    classifier = SeverityClassifier()
    classifier.load(model_path)
    
    # Load test data
    test_data = pd.read_csv(test_data_path)
    X_test = test_data.drop('severity', axis=1)
    y_test = test_data['severity'].values
    
    # Predict
    predictions = classifier.predict(X_test)
    
    # Calculate metrics
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    
    accuracy = accuracy_score(y_test, predictions)
    conf_matrix = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, 
                                   target_names=['Low', 'Medium', 'High', 'Critical'])
    
    logger.info(f"\nAccuracy: {accuracy:.4f}")
    logger.info(f"\nConfusion Matrix:\n{conf_matrix}")
    logger.info(f"\nClassification Report:\n{report}")
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix.tolist(),
        'classification_report': report
    }


def evaluate_rl_agent(agent_type='dqn',
                     model_path='models/saved_models/dqn_final.pth',
                     num_episodes=100):
    """
    Evaluate RL agent performance
    
    Args:
        agent_type: 'dqn' or 'ppo'
        model_path: Path to saved model
        num_episodes: Number of evaluation episodes
    
    Returns:
        Dict with evaluation metrics
    """
    logger.info(f"Evaluating {agent_type.upper()} agent...")
    
    # Create environment
    graph = create_city_graph()
    env = AmbulanceDispatchEnvironment(graph)
    
    # Load agent
    state_dim = 100
    action_dim = 10
    
    if agent_type.lower() == 'dqn':
        agent = DQNAgent(state_dim, action_dim)
        agent.load(model_path)
    elif agent_type.lower() == 'ppo':
        agent = PPOAgent(state_dim, action_dim)
        agent.load(model_path)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    # Run evaluation episodes
    results = {
        'episode_rewards': [],
        'response_times': [],
        'dispatches_completed': [],
        'success_rate': []
    }
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False
        
        # Generate initial emergencies
        for _ in range(3):
            env.generate_emergency()
        
        while not done:
            # Periodic emergency generation
            if np.random.random() < 0.2:
                env.generate_emergency()
            
            # Select action (no exploration)
            if agent_type.lower() == 'dqn':
                action = agent.select_action(state, explore=False)
            else:
                action, _, _ = agent.select_action(state)
            
            state, reward, done, info = env.step(action)
            episode_reward += reward
        
        # Collect statistics
        stats = env.get_statistics()
        results['episode_rewards'].append(episode_reward)
        results['response_times'].append(stats.get('avg_response_time', 0))
        results['dispatches_completed'].append(stats.get('completed_dispatches', 0))
        results['success_rate'].append(stats.get('completion_rate', 0))
        
        if (episode + 1) % 10 == 0:
            logger.info(f"Episode {episode + 1}/{num_episodes} completed")
    
    # Calculate summary statistics
    summary = {
        'avg_reward': np.mean(results['episode_rewards']),
        'std_reward': np.std(results['episode_rewards']),
        'avg_response_time': np.mean(results['response_times']),
        'std_response_time': np.std(results['response_times']),
        'avg_dispatches': np.mean(results['dispatches_completed']),
        'avg_success_rate': np.mean(results['success_rate'])
    }
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Evaluation Summary ({num_episodes} episodes):")
    logger.info(f"  Average Reward: {summary['avg_reward']:.2f} ± {summary['std_reward']:.2f}")
    logger.info(f"  Average Response Time: {summary['avg_response_time']:.2f}s ± {summary['std_response_time']:.2f}s")
    logger.info(f"  Average Dispatches: {summary['avg_dispatches']:.2f}")
    logger.info(f"  Success Rate: {summary['avg_success_rate']:.2%}")
    logger.info(f"{'='*50}\n")
    
    return summary, results


def compare_agents(agent_configs, num_episodes=50):
    """
    Compare multiple agent configurations
    
    Args:
        agent_configs: List of dicts with 'type' and 'path' keys
        num_episodes: Number of episodes per agent
    
    Returns:
        Comparison results
    """
    logger.info("Comparing multiple agents...")
    
    comparison = {}
    
    for config in agent_configs:
        name = config.get('name', config['type'])
        logger.info(f"\nEvaluating {name}...")
        
        summary, _ = evaluate_rl_agent(
            agent_type=config['type'],
            model_path=config['path'],
            num_episodes=num_episodes
        )
        
        comparison[name] = summary
    
    # Create comparison DataFrame
    df = pd.DataFrame(comparison).T
    
    logger.info("\n" + "="*70)
    logger.info("COMPARISON RESULTS")
    logger.info("="*70)
    logger.info(df.to_string())
    logger.info("="*70 + "\n")
    
    # Save results
    df.to_csv('logs/agent_comparison.csv')
    logger.info("Comparison saved to logs/agent_comparison.csv")
    
    return df


