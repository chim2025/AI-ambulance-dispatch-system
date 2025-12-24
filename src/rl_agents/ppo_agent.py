# ============================================================
# FILE: src/rl_agents/ppo_agent.py
# ============================================================

import torch
import torch.nn.functional as F
import numpy as np
from src.rl_agents.networks import ActorCritic
import logging

logger = logging.getLogger(__name__)


class PPOAgent:
    """Proximal Policy Optimization Agent"""
    
    def __init__(self, state_dim, action_dim, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Load config
        config = config or {}
        self.learning_rate = config.get('learning_rate', 0.0003)
        self.gamma = config.get('gamma', 0.99)
        self.eps_clip = config.get('eps_clip', 0.2)
        self.k_epochs = config.get('k_epochs', 4)
        self.value_coef = config.get('value_coef', 0.5)
        self.entropy_coef = config.get('entropy_coef', 0.01)
        
        # Policy network
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), 
            lr=self.learning_rate
        )
        
        # Memory for episode
        self.memory = {
            'states': [],
            'actions': [],
            'log_probs': [],
            'rewards': [],
            'values': [],
            'dones': []
        }
        
    def select_action(self, state):
        """Select action and compute log probability"""
        state = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.act(state)
        
        return action, log_prob, value
    
    def store_transition(self, state, action, log_prob, reward, value, done):
        """Store transition in memory"""
        self.memory['states'].append(state)
        self.memory['actions'].append(action)
        self.memory['log_probs'].append(log_prob)
        self.memory['rewards'].append(reward)
        self.memory['values'].append(value)
        self.memory['dones'].append(done)
    
    def compute_returns(self):
        """Compute discounted returns and advantages (GAE)"""
        returns = []
        advantages = []
        
        R = 0
        for reward, value, done in zip(
            reversed(self.memory['rewards']),
            reversed(self.memory['values']),
            reversed(self.memory['dones'])
        ):
            if done:
                R = 0
            
            R = reward + self.gamma * R
            returns.insert(0, R)
            advantages.insert(0, R - value.item())
        
        # Normalize advantages
        advantages = torch.tensor(advantages, dtype=torch.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        returns = torch.tensor(returns, dtype=torch.float32)
        
        return returns, advantages
    
    def update(self):
        """Update policy using PPO"""
        if len(self.memory['states']) == 0:
            return None
        
        # Prepare tensors
        old_states = torch.FloatTensor(np.array(self.memory['states']))
        old_actions = torch.LongTensor(self.memory['actions'])
        old_log_probs = torch.stack(self.memory['log_probs']).detach()
        
        # Compute returns and advantages
        returns, advantages = self.compute_returns()
        
        total_loss = 0
        
        # PPO update for k epochs
        for epoch in range(self.k_epochs):
            # Evaluate actions
            log_probs, state_values, entropy = self.policy.evaluate(old_states, old_actions)
            
            # Compute ratios
            ratios = torch.exp(log_probs - old_log_probs)
            
            # Clipped surrogate loss
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Total loss
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(state_values.squeeze(), returns)
            entropy_loss = -entropy.mean()
            
            loss = (
                actor_loss + 
                self.value_coef * critic_loss + 
                self.entropy_coef * entropy_loss
            )
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        # Clear memory
        for key in self.memory:
            self.memory[key].clear()
        
        return total_loss / self.k_epochs
    
    def save(self, filepath):
        """Save agent"""
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, filepath)
        logger.info(f"PPO agent saved to {filepath}")
    
    def load(self, filepath):
        """Load agent"""
        checkpoint = torch.load(filepath)
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        logger.info(f"PPO agent loaded from {filepath}")