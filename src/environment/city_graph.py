# ============================================================
# FILE: src/environment/city_graph.py
# ============================================================

import networkx as nx
import numpy as np


def create_city_graph(num_nodes=100, seed=42):
    """
    Create a synthetic city road network graph
    
    Args:
        num_nodes: Number of intersections/nodes
        seed: Random seed for reproducibility
    
    Returns:
        NetworkX graph representing the city
    """
    np.random.seed(seed)
    
    # Create a grid-like structure with some randomness
    grid_size = int(np.sqrt(num_nodes))
    G = nx.grid_2d_graph(grid_size, grid_size)
    
    # Convert to simple graph with integer nodes
    H = nx.convert_node_labels_to_integers(G)
    
    # Add edges with random weights (travel times)
    for u, v in H.edges():
        # Base travel time (30-120 seconds)
        base_time = np.random.uniform(30, 120)
        
        # Distance (500-2000 meters)
        distance = np.random.uniform(500, 2000)
        
        H[u][v]['travel_time'] = base_time
        H[u][v]['length'] = distance
        H[u][v]['speed_limit'] = distance / base_time * 3.6  # km/h
    
    # Add some random shortcuts (to make it less grid-like)
    num_shortcuts = num_nodes // 10
    nodes = list(H.nodes())
    
    for _ in range(num_shortcuts):
        u, v = np.random.choice(nodes, 2, replace=False)
        if not H.has_edge(u, v):
            H.add_edge(u, v,
                      travel_time=np.random.uniform(40, 100),
                      length=np.random.uniform(800, 1500),
                      speed_limit=np.random.uniform(30, 50))
    
    return H


def add_traffic_to_graph(G, traffic_multiplier=1.0):
    """
    Modify edge weights based on traffic conditions
    
    Args:
        G: NetworkX graph
        traffic_multiplier: Multiplier for travel times (1.0 = normal, 2.0 = heavy traffic)
    """
    for u, v in G.edges():
        base_time = G[u][v].get('travel_time', 60)
        G[u][v]['travel_time'] = base_time * traffic_multiplier
    
    return G