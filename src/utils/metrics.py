import json
import numpy as np
from typing import Dict, List


class MetricsTracker:
    """Track training and evaluation metrics"""
    
    def __init__(self):
        self.episode_metrics = {
            'episode': [],
            'reward': [],
            'loss': [],
            'epsilon': [],
            'avg_response_time': [],
            'completed_dispatches': []
        }
        
        self.eval_metrics = {
            'episode': [],
            'eval_reward': [],
            'eval_response_time': []
        }
    
    def add_episode_metrics(self, episode, reward, loss, epsilon, 
                           avg_response_time, completed_dispatches):
        """Add metrics for a training episode"""
        self.episode_metrics['episode'].append(episode)
        self.episode_metrics['reward'].append(reward)
        self.episode_metrics['loss'].append(loss)
        self.episode_metrics['epsilon'].append(epsilon)
        self.episode_metrics['avg_response_time'].append(avg_response_time)
        self.episode_metrics['completed_dispatches'].append(completed_dispatches)
    
    def add_eval_metrics(self, episode, eval_reward, eval_response_time):
        """Add evaluation metrics"""
        self.eval_metrics['episode'].append(episode)
        self.eval_metrics['eval_reward'].append(eval_reward)
        self.eval_metrics['eval_response_time'].append(eval_response_time)
    
    def get_summary(self, last_n=100) -> Dict:
        """Get summary statistics of last N episodes"""
        if len(self.episode_metrics['episode']) < last_n:
            last_n = len(self.episode_metrics['episode'])
        
        return {
            'avg_reward': np.mean(self.episode_metrics['reward'][-last_n:]),
            'avg_loss': np.mean(self.episode_metrics['loss'][-last_n:]),
            'avg_response_time': np.mean(self.episode_metrics['avg_response_time'][-last_n:]),
            'total_dispatches': sum(self.episode_metrics['completed_dispatches'][-last_n:])
        }
    
    def save(self, filepath):
        """Save metrics to JSON file"""
        metrics = {
            'episode_metrics': self.episode_metrics,
            'eval_metrics': self.eval_metrics
        }
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
    
    def load(self, filepath):
        """Load metrics from JSON file"""
        with open(filepath, 'r') as f:
            metrics = json.load(f)
        
        self.episode_metrics = metrics['episode_metrics']
        self.eval_metrics = metrics['eval_metrics']