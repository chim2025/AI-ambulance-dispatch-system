# ============================================================
# FILE: training/train_traffic_model.py
# ============================================================

import sys
import argparse
import yaml
from pathlib import Path
import logging
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_models.traffic_predictor import TrafficPredictor, TrafficDataPreprocessor, train_traffic_model
from src.preprocessing.data_loader import load_traffic_data
from src.preprocessing.normalization import DataNormalizer
from src.utils.logger import setup_logger
from src.ml_models.model_utils import get_device, evaluate_regression

logger = logging.getLogger(__name__)


def train_traffic_predictor(config_path='config/model_config.yaml'):
    """Train traffic prediction model"""
    
    # Setup logging
    setup_logger('logs/training_traffic.log')
    logger.info("Starting traffic predictor training...")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    traffic_config = config.get('traffic_predictor', {})
    
    # Load data
    sequences, targets = load_traffic_data(
        'data/raw/traffic_data.csv',
        sequence_length=traffic_config.get('sequence_length', 12)
    )
    
    # Normalize
    preprocessor = TrafficDataPreprocessor(
        sequence_length=traffic_config.get('sequence_length', 12)
    )
    
    # Normalize sequences
    original_shape = sequences.shape
    sequences_flat = sequences.reshape(-1, sequences.shape[-1])
    sequences_normalized = preprocessor.normalize(sequences_flat, fit=True)
    sequences = sequences_normalized.reshape(original_shape)
    
    # Normalize targets
    targets = (targets - targets.mean()) / targets.std()
    
    # Split data
    train_size = int(0.7 * len(sequences))
    val_size = int(0.15 * len(sequences))
    
    X_train = sequences[:train_size]
    y_train = targets[:train_size]
    
    X_val = sequences[train_size:train_size + val_size]
    y_val = targets[train_size:train_size + val_size]
    
    X_test = sequences[train_size + val_size:]
    y_test = targets[train_size + val_size:]
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val)
    )
    
    batch_size = traffic_config.get('batch_size', 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Create model
    device = get_device()
    model = TrafficPredictor(
        input_size=X_train.shape[-1],
        hidden_size=traffic_config.get('hidden_size', 128),
        num_layers=traffic_config.get('num_layers', 2),
        dropout=traffic_config.get('dropout', 0.2)
    )
    
    # Train
    logger.info("Training model...")
    model = train_traffic_model(
        model, train_loader, val_loader,
        epochs=traffic_config.get('epochs', 50),
        device=device
    )
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_pred = model(X_test_tensor).cpu().numpy().flatten()
    
    metrics = evaluate_regression(y_test, y_pred)
    
    # Save model
    torch.save(model.state_dict(), 'models/saved_models/traffic_predictor.pth')
    
    logger.info("Training completed!")
    
    return model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train traffic predictor')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                       help='Path to configuration file')
    args = parser.parse_args()
    
    train_traffic_predictor(args.config)

