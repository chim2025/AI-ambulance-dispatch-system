# ============================================================
# FILE: src/ml_models/traffic_predictor.py
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TrafficPredictor(nn.Module):
    """LSTM-based traffic prediction model"""
    
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(TrafficPredictor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            hidden_size, 
            num_heads=4,
            dropout=dropout
        )
        
        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, sequence_length, features)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Use the last time step
        output = self.fc(attn_out[:, -1, :])
        
        return output


class TrafficDataPreprocessor:
    """Preprocess traffic data for LSTM"""
    
    def __init__(self, sequence_length=12):
        self.sequence_length = sequence_length
        self.scaler_params = {}
        
    def normalize(self, data, fit=True):
        """Normalize data to [0, 1] range"""
        if fit:
            self.scaler_params['min'] = np.min(data, axis=0)
            self.scaler_params['max'] = np.max(data, axis=0)
        
        min_val = self.scaler_params['min']
        max_val = self.scaler_params['max']
        
        # Avoid division by zero
        range_val = max_val - min_val
        range_val[range_val == 0] = 1
        
        normalized = (data - min_val) / range_val
        return normalized
    
    def denormalize(self, data):
        """Denormalize data back to original scale"""
        min_val = self.scaler_params['min']
        max_val = self.scaler_params['max']
        range_val = max_val - min_val
        
        return data * range_val + min_val
    
    def create_sequences(self, traffic_data):
        """Create sequences for time-series prediction"""
        sequences = []
        targets = []
        
        for i in range(len(traffic_data) - self.sequence_length):
            seq = traffic_data[i:i + self.sequence_length]
            target = traffic_data[i + self.sequence_length, 0]  # Predict travel time
            
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)


def train_traffic_model(model, train_loader, val_loader, epochs=50, device='cpu'):
    """Train traffic prediction model"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions.squeeze(), batch_y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                predictions = model(batch_x)
                loss = criterion(predictions.squeeze(), batch_y)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/checkpoints/traffic_best.pth')
    
    return model

