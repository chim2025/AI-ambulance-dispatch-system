# ============================================================
# FILE: src/routing/graph_algorithms.py
# ============================================================

import networkx as nx
import numpy as np
from typing import List, Set, Dict
import logging

logger = logging.getLogger(__name__)


def find_central_nodes(graph: nx.Graph, k: int = 5) -> List[int]:
    """
    Find k most central nodes (good for ambulance stations)
    
    Uses betweenness centrality
    """
    centrality = nx.betweenness_centrality(graph, weight='travel_time')
    
    # Sort by centrality
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    
    central_nodes = [node for node, _ in sorted_nodes[:k]]
    
    logger.info(f"Found {k} central nodes: {central_nodes}")
    
    return central_nodes


def calculate_coverage(graph: nx.Graph, station_locations: List[int],
                      max_response_time: float = 480) -> float:
    """
    Calculate what fraction of nodes can be reached within max_response_time
    
    Args:
        graph: Road network
        station_locations: Ambulance station locations
        max_response_time: Maximum acceptable response time (seconds)
    
    Returns:
        Coverage fraction (0 to 1)
    """
    all_nodes = set(graph.nodes())
    covered_nodes = set()
    
    for station in station_locations:
        # Find all nodes reachable within time limit
        lengths = nx.single_source_dijkstra_path_length(
            graph, station, cutoff=max_response_time, weight='travel_time'
        )
        covered_nodes.update(lengths.keys())
    
    coverage = len(covered_nodes) / len(all_nodes)
    
    logger.info(f"Coverage: {coverage:.2%} of nodes within {max_response_time}s")
    
    return coverage


def optimize_station_placement(graph: nx.Graph, num_stations: int,
                               max_response_time: float = 480) -> List[int]:
    """
    Optimize placement of ambulance stations to maximize coverage
    
    Uses greedy set cover approximation
    """
    all_nodes = set(graph.nodes())
    selected_stations = []
    covered_nodes = set()
    
    for _ in range(num_stations):
        best_station = None
        best_new_coverage = 0
        
        # Try each uncovered node as potential station
        for candidate in all_nodes - set(selected_stations):
            # Calculate what this station would cover
            lengths = nx.single_source_dijkstra_path_length(
                graph, candidate, cutoff=max_response_time, weight='travel_time'
            )
            reachable = set(lengths.keys())
            
            # Count new nodes covered
            new_coverage = len(reachable - covered_nodes)
            
            if new_coverage > best_new_coverage:
                best_new_coverage = new_coverage
                best_station = candidate
        
        if best_station is not None:
            selected_stations.append(best_station)
            lengths = nx.single_source_dijkstra_path_length(
                graph, best_station, cutoff=max_response_time, weight='travel_time'
            )
            covered_nodes.update(lengths.keys())
    
    final_coverage = len(covered_nodes) / len(all_nodes)
    logger.info(f"Optimized {num_stations} stations with {final_coverage:.2%} coverage")
    
    return selected_stations


def detect_bottlenecks(graph: nx.Graph, threshold: float = 0.8) -> List[Tuple]:
    """
    Detect bottleneck edges (high betweenness centrality)
    
    Returns list of edges that are critical for routing
    """
    edge_centrality = nx.edge_betweenness_centrality(graph, weight='travel_time')
    
    # Normalize
    max_centrality = max(edge_centrality.values()) if edge_centrality else 1
    
    bottlenecks = [
        edge for edge, centrality in edge_centrality.items()
        if centrality / max_centrality > threshold
    ]
    
    logger.info(f"Found {len(bottlenecks)} bottleneck edges")
    
    return bottlenecks

