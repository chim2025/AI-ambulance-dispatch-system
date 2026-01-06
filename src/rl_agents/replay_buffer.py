# FILE: src/rl_agents/replay_buffer.py
# ============================================================

import numpy as np
from collections import deque
import random
import torch
import logging

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN
    Stores transitions and samples mini-batches for training
    """
    
    def __init__(self, capacity=10000):
        """
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(self, state, action, reward, next_state, done):
        """
        Add a transition to the buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """
        Sample a random batch of transitions
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Batch of (states, actions, rewards, next_states, dones) as tensors
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones)
        )
    
    def sample_prioritized(self, batch_size, priority_func=None):
        """
        Sample with priority (for Prioritized Experience Replay)
        
        Args:
            batch_size: Number of samples
            priority_func: Function to calculate priority for each transition
        
        Returns:
            Batch of transitions
        """
        if priority_func is None:
            # Fall back to uniform sampling
            return self.sample(batch_size)
        
        # Calculate priorities
        priorities = [priority_func(t) for t in self.buffer]
        priorities = np.array(priorities)
        priorities = priorities / priorities.sum()
        
        # Sample indices based on priorities
        indices = np.random.choice(
            len(self.buffer), 
            size=min(batch_size, len(self.buffer)),
            replace=False,
            p=priorities
        )
        
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones)
        )
    
    def __len__(self):
        """Return current size of buffer"""
        return len(self.buffer)
    
    def clear(self):
        """Clear the buffer"""
        self.buffer.clear()
        logger.info("Replay buffer cleared")
    
    def save(self, filepath):
        """Save buffer to disk"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(list(self.buffer), f)
        logger.info(f"Replay buffer saved to {filepath}")
    
    def load(self, filepath):
        """Load buffer from disk"""
        import pickle
        with open(filepath, 'rb') as f:
            transitions = pickle.load(f)
        
        self.buffer = deque(transitions, maxlen=self.capacity)
        logger.info(f"Replay buffer loaded from {filepath} ({len(self.buffer)} transitions)")


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer
    Samples transitions based on their TD error
    """
    
    def __init__(self, capacity=10000, alpha=0.6, beta=0.4):
        """
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = fully prioritized)
            beta: Importance sampling exponent
        """
        super().__init__(capacity)
        self.alpha = alpha
        self.beta = beta
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def push(self, state, action, reward, next_state, done):
        """Add transition with max priority"""
        super().push(state, action, reward, next_state, done)
        self.priorities.append(self.max_priority)
    
    def sample(self, batch_size):
        """Sample based on priorities"""
        if len(self.buffer) == 0:
            return None
        
        # Calculate sampling probabilities
        priorities = np.array(list(self.priorities))
        probs = priorities ** self.alpha
        probs = probs / probs.sum()
        
        # Sample indices
        indices = np.random.choice(
            len(self.buffer),
            size=min(batch_size, len(self.buffer)),
            replace=False,
            p=probs
        )
        
        # Get samples
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
            torch.FloatTensor(weights),
            indices
        )
    
    def update_priorities(self, indices, priorities):
        """Update priorities for sampled transitions"""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)

