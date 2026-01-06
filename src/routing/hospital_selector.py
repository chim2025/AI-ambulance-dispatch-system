# ============================================================
# FILE: src/routing/hospital_selector.py
# ============================================================

import numpy as np
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class HospitalSelector:
    """Select optimal hospital for emergency"""
    
    def __init__(self, hospitals: List[Dict]):
        self.hospitals = hospitals
    
    def select_hospital(self, emergency: Dict, 
                       ambulance_location: int,
                       route_optimizer) -> Tuple[int, float]:
        """
        Select best hospital considering multiple factors
        
        Args:
            emergency: Emergency details (severity, required_specialty)
            ambulance_location: Current ambulance position
            route_optimizer: RouteOptimizer instance
        
        Returns:
            hospital_id, score
        """
        scores = []
        
        for hospital in self.hospitals:
            score = self._calculate_hospital_score(
                hospital, emergency, ambulance_location, route_optimizer
            )
            scores.append((hospital['id'], score))
        
        # Select hospital with highest score
        best_hospital, best_score = max(scores, key=lambda x: x[1])
        
        logger.info(f"Selected hospital {best_hospital} with score {best_score:.2f}")
        
        return best_hospital, best_score
    
    def _calculate_hospital_score(self, hospital: Dict, emergency: Dict,
                                  ambulance_location: int,
                                  route_optimizer) -> float:
        """Calculate composite score for hospital selection"""
        score = 0
        
        # Factor 1: Travel time (negative impact)
        path, travel_time = route_optimizer.shortest_path(
            ambulance_location, hospital['position']
        )
        
        if travel_time == float('inf'):
            return -1000  # Unreachable
        
        # Normalize to 0-100 scale (lower is better)
        time_score = max(0, 100 - (travel_time / 60))  # Penalty per minute
        score += time_score * 0.4
        
        # Factor 2: Specialty match
        required_specialty = emergency.get('required_specialty', 'general')
        if required_specialty in hospital.get('specialties', ['general']):
            score += 30
        
        # Factor 3: Hospital capacity (lower occupancy is better)
        capacity_score = (1 - hospital.get('capacity', 0.5)) * 20
        score += capacity_score
        
        # Factor 4: Severity consideration
        severity = emergency.get('severity', 1)
        if severity >= 2:  # High severity
            # For critical cases, prioritize specialty match over distance
            if required_specialty in hospital.get('specialties', []):
                score += 20
        
        return score
    
    def get_hospital_recommendations(self, emergency: Dict,
                                    ambulance_location: int,
                                    route_optimizer,
                                    top_k: int = 3) -> List[Dict]:
        """
        Get top K hospital recommendations
        
        Returns:
            List of dicts with hospital info and scores
        """
        recommendations = []
        
        for hospital in self.hospitals:
            score = self._calculate_hospital_score(
                hospital, emergency, ambulance_location, route_optimizer
            )
            
            path, travel_time = route_optimizer.shortest_path(
                ambulance_location, hospital['position']
            )
            
            recommendations.append({
                'hospital_id': hospital['id'],
                'hospital_name': hospital.get('name', f"Hospital {hospital['id']}"),
                'score': score,
                'travel_time': travel_time,
                'distance': len(path) if path else 0,
                'has_specialty': emergency.get('required_specialty') in hospital.get('specialties', []),
                'capacity': hospital.get('capacity', 0.5)
            })
        
        # Sort by score
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:top_k]

