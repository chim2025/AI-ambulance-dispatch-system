
import numpy as np
import networkx as nx
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class AmbulanceDispatchEnvironment:
    """
    Simulation environment for ambulance dispatch
    Implements OpenAI Gym-like interface
    """
    
    def __init__(self, city_graph, config=None):
        """
        Args:
            city_graph: NetworkX graph representing road network
            config: Configuration dictionary
        """
        self.graph = city_graph
        config = config or {}
        
        self.num_ambulances = config.get('num_ambulances', 10)
        self.num_hospitals = config.get('num_hospitals', 5)
        self.max_steps = config.get('max_steps', 200)
        
       
        self.ambulances = []
        self.hospitals = []
        self.active_emergencies = []
        self.completed_dispatches = []
        
        
        self.current_time = 0
        self.steps_taken = 0
        
    
        self.total_response_time = 0
        self.total_emergencies = 0
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.ambulances = self._initialize_ambulances()
        self.hospitals = self._initialize_hospitals()
        self.active_emergencies = []
        self.completed_dispatches = []
        
        self.current_time = 0
        self.steps_taken = 0
        self.total_response_time = 0
        self.total_emergencies = 0
        
        logger.info("Environment reset")
        return self.get_state()
    
    def _initialize_ambulances(self) -> List[Dict]:
        """Initialize ambulance fleet"""
        nodes = list(self.graph.nodes())
        positions = np.random.choice(nodes, self.num_ambulances, replace=False)
        
        ambulances = []
        for i, pos in enumerate(positions):
            ambulances.append({
                'id': i,
                'position': pos,
                'status': 'available',
                'fuel': 1.0,
                'current_emergency': None,
                'distance_traveled': 0
            })
        
        return ambulances
    
    def _initialize_hospitals(self) -> List[Dict]:
        """Initialize hospitals"""
        nodes = list(self.graph.nodes())
        positions = np.random.choice(nodes, self.num_hospitals, replace=False)
        
        hospitals = []
        for i, pos in enumerate(positions):
            hospitals.append({
                'id': i,
                'position': pos,
                'capacity': np.random.uniform(0.3, 0.9),
                'specialties': ['general', 'trauma', 'cardiac', 'stroke']
            })
        
        return hospitals
    
    def generate_emergency(self) -> Dict:
        """Generate a random emergency"""
        nodes = list(self.graph.nodes())
        location = np.random.choice(nodes)
        
      
        hour = self.current_time % 24
        if 22 <= hour or hour <= 6:
            severity = np.random.choice([2, 3], p=[0.6, 0.4])
        else:
            severity = np.random.choice([0, 1, 2, 3], p=[0.2, 0.4, 0.3, 0.1])
        
        emergency = {
            'id': self.total_emergencies,
            'location': location,
            'severity': severity,
            'time_called': self.current_time,
            'required_specialty': np.random.choice(['general', 'trauma', 'cardiac', 'stroke'])
        }
        
        self.active_emergencies.append(emergency)
        self.total_emergencies += 1
        
        return emergency
    
    def get_state(self) -> np.ndarray:
        """Get current state representation"""
        state = []
        
   
        for amb in self.ambulances:
            state.extend([
                float(amb['position']) / len(self.graph.nodes), 
                1.0 if amb['status'] == 'available' else 0.0,
                amb['fuel']
            ])
        
      
        if self.active_emergencies:
            emergency = self.active_emergencies[0]
            state.extend([
                float(emergency['location']) / len(self.graph.nodes),
                float(emergency['severity']) / 3.0,
                float(self.current_time - emergency['time_called']) / 600.0, 
                1.0
            ])
        else:
            state.extend([0.0, 0.0, 0.0, 0.0])
        
      
        for hosp in self.hospitals:
            state.append(hosp['capacity'])
        
      
        state.extend([
            float(self.current_time % 24) / 24.0, 
            float((self.current_time // 24) % 7) / 7.0  
        ])
        
        return np.array(state, dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action in environment
        
        Args:
            action: Ambulance ID to dispatch
        
        Returns:
            next_state, reward, done, info
        """
        self.steps_taken += 1
        
        
        if not self.active_emergencies:
            
            return self.get_state(), -1.0, False, {'no_emergency': True}
        
        emergency = self.active_emergencies[0]
        
        
        if action >= len(self.ambulances) or action < 0:
            return self.get_state(), -10.0, False, {'error': 'invalid_action'}
        
        ambulance = self.ambulances[action]
        
        
        if ambulance['status'] != 'available':
            return self.get_state(), -5.0, False, {'error': 'ambulance_busy'}
        
        
        travel_time, distance = self._calculate_route(
            ambulance['position'],
            emergency['location']
        )
        
        
        ambulance['status'] = 'en_route'
        ambulance['current_emergency'] = emergency['id']
        ambulance['distance_traveled'] += distance
        ambulance['fuel'] -= distance * 0.01  
        
       
        self.current_time += travel_time
        
        
        response_time = self.current_time - emergency['time_called']
        reward = self._calculate_reward(emergency, ambulance, response_time)
        
        
        self.active_emergencies.pop(0)
        self.completed_dispatches.append({
            'emergency': emergency,
            'ambulance': action,
            'response_time': response_time,
            'reward': reward
        })
        
       
        self.total_response_time += response_time
        
        
        ambulance['status'] = 'available'
        ambulance['position'] = emergency['location']
        
       
        done = self.steps_taken >= self.max_steps
        
        info = {
            'response_time': response_time,
            'severity': emergency['severity'],
            'completed_dispatches': len(self.completed_dispatches)
        }
        
        return self.get_state(), reward, done, info
    
    def _calculate_route(self, start, end) -> Tuple[float, float]:
        """Calculate travel time and distance"""
        try:
            path = nx.shortest_path(
                self.graph, 
                start, 
                end, 
                weight='travel_time'
            )
            
            travel_time = sum(
                self.graph[path[i]][path[i+1]].get('travel_time', 60)
                for i in range(len(path) - 1)
            )
            
            distance = sum(
                self.graph[path[i]][path[i+1]].get('length', 1000)
                for i in range(len(path) - 1)
            )
            
            return travel_time, distance
        except (nx.NetworkXNoPath, nx.NodeNotFound):
           
            return 600.0, 10000.0
    
    def _calculate_reward(self, emergency, ambulance, response_time):
        """Calculate reward for dispatch decision"""
     
        severity_weight = [1.0, 1.5, 2.0, 3.0][emergency['severity']]
        time_penalty = -(response_time / 60.0) * severity_weight
        
       
        if response_time < 300:  
            time_penalty += 50
        elif response_time < 480: 
            time_penalty += 25
        
        
        if response_time > 900: 
            time_penalty -= 50
        
        
        fuel_bonus = ambulance['fuel'] * 5
        
        return time_penalty + fuel_bonus
    
    def get_statistics(self) -> Dict:
        """Get environment statistics"""
        if len(self.completed_dispatches) == 0:
            return {
                'avg_response_time': 0,
                'total_emergencies': 0,
                'completion_rate': 0
            }
        
        return {
            'avg_response_time': self.total_response_time / len(self.completed_dispatches),
            'total_emergencies': self.total_emergencies,
            'completed_dispatches': len(self.completed_dispatches),
            'completion_rate': len(self.completed_dispatches) / max(self.total_emergencies, 1)
        }