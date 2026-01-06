# ============================================================
# FILE: tests/test_routing.py
# ============================================================

import pytest
import sys
from pathlib import Path
import networkx as nx

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.routing.route_optimizer import RouteOptimizer
from src.routing.graph_algorithms import find_central_nodes, calculate_coverage
from src.environment.city_graph import create_city_graph


def test_shortest_path():
    """Test shortest path calculation"""
    graph = create_city_graph(num_nodes=25)
    optimizer = RouteOptimizer(graph)
    
    nodes = list(graph.nodes())
    start = nodes[0]
    end = nodes[-1]
    
    path, cost = optimizer.shortest_path(start, end)
    
    assert len(path) > 0
    assert cost > 0


def test_k_shortest_paths():
    """Test k shortest paths"""
    graph = create_city_graph(num_nodes=25)
    optimizer = RouteOptimizer(graph)
    
    nodes = list(graph.nodes())
    paths = optimizer.k_shortest_paths(nodes[0], nodes[-1], k=3)
    
    assert len(paths) <= 3
    assert all(len(path) > 0 for path, _ in paths)


def test_dynamic_reroute():
    """Test dynamic rerouting"""
    graph = create_city_graph(num_nodes=25)
    optimizer = RouteOptimizer(graph)
    
    nodes = list(graph.nodes())
    start = nodes[0]
    end = nodes[-1]
    
    # Block some edges
    blocked = [(nodes[1], nodes[2])]
    
    path, cost = optimizer.dynamic_reroute(start, end, blocked)
    
    # Check that blocked edge is not in path
    for i in range(len(path) - 1):
        assert (path[i], path[i+1]) not in blocked


def test_find_central_nodes():
    """Test finding central nodes"""
    graph = create_city_graph(num_nodes=25)
    
    central_nodes = find_central_nodes(graph, k=5)
    
    assert len(central_nodes) == 5
    assert all(node in graph.nodes() for node in central_nodes)


def test_coverage_calculation():
    """Test coverage calculation"""
    graph = create_city_graph(num_nodes=25)
    
    nodes = list(graph.nodes())
    stations = nodes[:3]
    
    coverage = calculate_coverage(graph, stations, max_response_time=600)
    
    assert 0 <= coverage <= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
