
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class TrafficSimulator:
    """Simulate dynamic traffic conditions"""
    
    def __init__(self, graph: nx.Graph, base_speeds: Dict = None):
        self.graph = graph
        self.base_speeds = base_speeds or {}
        self.current_time = 0
        
      
        for u, v, data in graph.edges(data=True):
            if 'base_travel_time' not in data:
                data['base_travel_time'] = data.get('travel_time', 60)
    
    def update_traffic(self, time_of_day: int, day_of_week: int,
                      incidents: List[Tuple[int, int]] = None):
       
        self.current_time = time_of_day
        
       
        traffic_multiplier = self._get_time_multiplier(time_of_day, day_of_week)
        
     
        for u, v, data in self.graph.edges(data=True):
            base_time = data['base_travel_time']
            
           
            new_time = base_time * traffic_multiplier
            
            variation = np.random.normal(1.0, 0.1)
            new_time *= max(0.5, variation)
            
           
            if incidents and (u, v) in incidents:
                new_time *= 2.0 
            
            data['travel_time'] = new_time
        
        logger.debug(f"Traffic updated for time {time_of_day}:00, "
                    f"multiplier {traffic_multiplier:.2f}")
    
    def _get_time_multiplier(self, hour: int, day_of_week: int) -> float:
        """Get traffic multiplier based on time"""
       
        is_weekend = day_of_week >= 5
        
       
        if not is_weekend:
            if hour in [7, 8, 9]:
                return 1.8 
            elif hour in [17, 18, 19]:
                return 2.0 
        
        
        if hour >= 23 or hour <= 6:
            return 0.6  
        
        
        if is_weekend and 10 <= hour <= 18:
            return 0.8 
        
        
        return 1.0
    
    def simulate_incident(self, edge: Tuple[int, int], 
                         duration: int = 3600,
                         severity: float = 2.0):
      
        u, v = edge
        
        if self.graph.has_edge(u, v):
            original_time = self.graph[u][v]['base_travel_time']
            self.graph[u][v]['travel_time'] = original_time * severity
            
            logger.info(f"Incident on edge {edge}, "
                       f"travel time increased by {(severity-1)*100:.0f}%")
        
        return duration
    
    def get_congestion_map(self) -> Dict[Tuple[int, int], float]:
        """
        Get current congestion levels for all edges
        
        Returns:
            Dict mapping edges to congestion ratio (current/base time)
        """
        congestion = {}
        
        for u, v, data in self.graph.edges(data=True):
            base_time = data['base_travel_time']
            current_time = data['travel_time']
            ratio = current_time / base_time
            congestion[(u, v)] = ratio
        
        return congestion
