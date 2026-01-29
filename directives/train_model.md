# Train Digital Twin Model

## Objective
Train the multi-modal predictive maintenance model for vehicle health monitoring.

## Prerequisites
- CMAPSS dataset available (CMAPSSData.zip)
- Scania trucks dataset available (aps+failure+at+scania+trucks.zip)
- Python environment with required dependencies installed
- Configuration file (`config.py`) properly set up

## Steps

### 1. Data Preparation
- Extract and load CMAPSS dataset for RUL prediction
- Load Scania trucks dataset for component classification
- Preprocess sensor data (normalization, sequence creation)
- Split data into train/validation/test sets

### 2. Model Training
Execute training for all four modules:
- **Engine RUL Predictor** (TFT): Train on CMAPSS turbofan engine data
- **Sensor Anomaly Graph** (GNN): Train on sensor correlation patterns
- **Battery Health Guard** (LSTM-VAE): Train on battery degradation sequences
- **Component Classifier** (XGBoost): Train on Scania failure data

### 3. Model Validation
- Evaluate each model on validation set
- Check metrics (RMSE for RUL, F1 for classification, reconstruction loss for anomaly)
- Save best checkpoints to `models/` directory

### 4. Logging & Monitoring
- Log training progress and metrics
- Save training curves and visualizations to `.tmp/`
- Generate training report

## Success Criteria
- All four models trained without errors
- Validation metrics meet minimum thresholds:
  - RUL RMSE < 20 cycles
  - Anomaly detection AUC > 0.85
  - Component classification F1 > 0.90
- Model checkpoints saved successfully

## Execution Scripts
- `execution/train_tft_model.py` - Train RUL predictor
- `execution/train_gnn_model.py` - Train anomaly detector
- `execution/train_lstm_vae.py` - Train battery health model
- `execution/train_xgboost.py` - Train component classifier

## Notes
- Training may take several hours depending on hardware
- Use GPU acceleration if available
- Monitor disk space in `.tmp/` for intermediate files
