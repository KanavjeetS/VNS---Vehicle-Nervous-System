# Run Inference

## Objective
Generate predictions using the trained digital twin model on new vehicle sensor data.

## Prerequisites
- Trained model checkpoints in `models/` directory
- Input sensor data in correct format
- Configuration file (`config.py`) matches training setup

## Steps

### 1. Load Models
- Load all four trained model checkpoints:
  - TFT model for RUL prediction
  - GNN model for anomaly detection
  - LSTM-VAE for battery health
  - XGBoost for component classification

### 2. Prepare Input Data
- Load new sensor readings
- Apply same preprocessing as training (normalization, sequence creation)
- Validate data format and completeness

### 3. Run Predictions
Execute inference for each module:
- **RUL Prediction**: Estimate remaining useful life in cycles
- **Anomaly Detection**: Identify abnormal sensor patterns
- **Battery Health**: Assess battery degradation level
- **Component Classification**: Predict which component may fail

### 4. Generate Report
- Combine predictions from all modules
- Create comprehensive health assessment
- Export results to file (JSON/CSV)
- Generate visualization dashboard (optional)

## Success Criteria
- All models load successfully
- Predictions generated without errors
- Output file created with valid predictions
- Results are interpretable and actionable

## Execution Scripts
- `execution/run_inference.py` - Main inference orchestrator
- `execution/export_predictions.py` - Export results to file

## Output Format
```json
{
  "timestamp": "2026-01-23T19:50:00",
  "vehicle_id": "VEH_001",
  "rul_prediction": {
    "remaining_cycles": 150,
    "confidence": 0.92
  },
  "anomaly_score": 0.15,
  "battery_health": {
    "degradation_level": 0.23,
    "estimated_cycles_remaining": 500
  },
  "component_risk": {
    "highest_risk_component": "Air Pressure System",
    "failure_probability": 0.78
  }
}
```

## Notes
- Inference is fast (< 1 second per vehicle)
- Can be run in batch mode for multiple vehicles
- Results stored in `.tmp/predictions/` by default
