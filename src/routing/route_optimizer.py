

import networkx as nx
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class RouteOptimizer:
    """Optimize ambulance routes using various algorithms"""
    
    def __init__(self, graph: nx.Graph):
        self.graph = graph
        
    def shortest_path(self, start: int, end: int, 
                     weight: str = 'travel_time') -> Tuple[List, float]:
        
        try:
            path = nx.shortest_path(self.graph, start, end, weight=weight)
            cost = nx.shortest_path_length(self.graph, start, end, weight=weight)
            return path, cost
        except nx.NetworkXNoPath:
            logger.warning(f"No path found from {start} to {end}")
            return [], float('inf')
    
    def k_shortest_paths(self, start: int, end: int, k: int = 3,
                        weight: str = 'travel_time') -> List[Tuple[List, float]]:
       
        try:
            paths = list(nx.shortest_simple_paths(
                self.graph, start, end, weight=weight
            ))
            
            results = []
            for path in paths[:k]:
                cost = sum(
                    self.graph[path[i]][path[i+1]][weight]
                    for i in range(len(path) - 1)
                )
                results.append((path, cost))
            
            return results
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            logger.warning(f"Could not find {k} paths from {start} to {end}")
            return []
    
    def a_star_path(self, start: int, end: int,
                   heuristic_func=None) -> Tuple[List, float]:
      
        if heuristic_func is None:
          
            def heuristic_func(u, v):
                return 0  
        
        try:
            path = nx.astar_path(
                self.graph, start, end, 
                heuristic=heuristic_func,
                weight='travel_time'
            )
            cost = nx.astar_path_length(
                self.graph, start, end,
                heuristic=heuristic_func,
                weight='travel_time'
            )
            return path, cost
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return [], float('inf')
    
    def multi_objective_path(self, start: int, end: int,
                           weights: Dict[str, float]) -> Tuple[List, Dict]:
      
       
        for u, v, data in self.graph.edges(data=True):
            combined = sum(
                data.get(obj, 0) * w 
                for obj, w in weights.items()
            )
            data['combined_weight'] = combined
        
      
        path, _ = self.shortest_path(start, end, weight='combined_weight')
        
       
        costs = {}
        for objective in weights.keys():
            if path:
                cost = sum(
                    self.graph[path[i]][path[i+1]].get(objective, 0)
                    for i in range(len(path) - 1)
                )
                costs[objective] = cost
        
        return path, costs
    
    def dynamic_reroute(self, current_pos: int, destination: int,
                       blocked_edges: List[Tuple[int, int]]) -> Tuple[List, float]:
        
      
        G_temp = self.graph.copy()
        G_temp.remove_edges_from(blocked_edges)
        
        try:
            path = nx.shortest_path(
                G_temp, current_pos, destination, 
                weight='travel_time'
            )
            cost = nx.shortest_path_length(
                G_temp, current_pos, destination,
                weight='travel_time'
            )
            
            logger.info(f"Rerouted from {current_pos} to {destination}, "
                       f"avoiding {len(blocked_edges)} blocked edges")
            
            return path, cost
        except nx.NetworkXNoPath:
            logger.error("No alternative route found")
            return [], float('inf')
    
    def calculate_eta(self, path: List[int], current_time: float = 0,
                     traffic_multiplier: float = 1.0) -> float:
        
        if not path or len(path) < 2:
            return 0
        
        total_time = 0
        for i in range(len(path) - 1):
            edge_time = self.graph[path[i]][path[i+1]]['travel_time']
            total_time += edge_time * traffic_multiplier
        
        eta = current_time + total_time
        return eta

