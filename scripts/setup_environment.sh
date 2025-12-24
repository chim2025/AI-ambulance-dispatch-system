# ============================================================
# FILE: scripts/setup_environment.sh
# ============================================================

#!/bin/bash

# Setup script for AI Ambulance Dispatch System

echo "Setting up AI Ambulance Dispatch System..."

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directory structure..."
mkdir -p data/raw data/processed data/synthetic
mkdir -p models/saved_models models/checkpoints
mkdir -p logs

# Generate synthetic data
echo "Generating synthetic data..."
python data/synthetic/generate_synthetic_data.py

# Install package in development mode
echo "Installing package..."
pip install -e .

echo "Setup complete!"
echo "To activate the environment, run: source venv/bin/activate"
echo "To train a model, run: python training/train_dqn_agent.py"

