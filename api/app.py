from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rl_agents.dqn_agent import DQNAgent
from src.rl_agents.ppo_agent import PPOAgent
from src.environment.dispatch_env import AmbulanceDispatchEnvironment
from src.environment.city_graph import create_city_graph
from src.ml_models.severity_classifier import SeverityClassifier


app = FastAPI(
    title="AI Ambulance Dispatch API",
    description="Intelligent emergency dispatch system using AI routing",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


agent = None
classifier = None
env = None



class EmergencyRequest(BaseModel):
    location: dict
    transcript: str
    caller_age: Optional[int] = None
    location_type: Optional[str] = "residential"


class DispatchResponse(BaseModel):
    ambulance_id: int
    estimated_arrival_time: float
    route: List[dict]
    severity: int
    confidence: float


class AmbulanceStatus(BaseModel):
    id: int
    status: str
    location: dict
    fuel_level: float


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    global agent, classifier, env
    
   
    classifier = SeverityClassifier()
    try:
        classifier.load('models/saved_models/severity_classifier.pkl')
        print("Severity classifier loaded")
    except:
        print("Warning: Severity classifier not found")
    
  
    city_graph = create_city_graph()
    env = AmbulanceDispatchEnvironment(city_graph)
    
    state_dim = 100
    action_dim = 10
    
    try:
        agent = DQNAgent(state_dim, action_dim)
        agent.load('models/saved_models/dqn_final.pth')
        print("DQN agent loaded")
    except:
        try:
            agent = PPOAgent(state_dim, action_dim)
            agent.load('models/saved_models/ppo_final.pth')
            print("PPO agent loaded")
        except:
            print("Warning: No trained agent found, using random policy")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Ambulance Dispatch API",
        "version": "1.0.0",
        "status": "operational"
    }


@app.post("/dispatch", response_model=DispatchResponse)
async def dispatch_ambulance(request: EmergencyRequest):
    
    if agent is None or env is None:
        raise HTTPException(status_code=503, detail="Agent not loaded")
    
  
    severity = 2  
    confidence = 0.5
    
    if classifier is not None:
    
        pass
    
 
    state = env.get_state()

    if isinstance(agent, DQNAgent):
        ambulance_id = agent.select_action(state, explore=False)
    else:  # PPO
        action, _, _ = agent.select_action(state)
        ambulance_id = action
    

    eta = np.random.uniform(300, 900) 
    

    route = [
        {"lat": request.location["lat"], "lon": request.location["lon"]},
        {"lat": request.location["lat"] + 0.01, "lon": request.location["lon"] + 0.01}
    ]
    
    return DispatchResponse(
        ambulance_id=ambulance_id,
        estimated_arrival_time=eta,
        route=route,
        severity=severity,
        confidence=confidence
    )


@app.get("/ambulances", response_model=List[AmbulanceStatus])
async def get_ambulances():
    """Get status of all ambulances"""
    if env is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    ambulances = []
    for amb in env.ambulances:
        ambulances.append(AmbulanceStatus(
            id=amb['id'],
            status=amb['status'],
            location={"node": int(amb['position'])},
            fuel_level=amb['fuel']
        ))
    
    return ambulances


@app.get("/statistics")
async def get_statistics():
    """Get system statistics"""
    if env is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    stats = env.get_statistics()
    return stats


@app.post("/reset")
async def reset_environment():
    """Reset the simulation environment"""
    if env is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    env.reset()
    return {"message": "Environment reset successfully"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)