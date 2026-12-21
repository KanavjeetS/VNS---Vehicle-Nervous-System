# Layer 3: Execution (The Workers)

This folder contains deterministic Python scripts that perform the heavy lifting.

## Core Modules
1.  **Data Loader (`data_loader.py`):**
    - Handles data ingestion for Engine (C-MAPSS), Brakes (Scania), and Battery.
2.  **Training (`train.py`):**
    - Trains the subsystem models (Engine, Brakes, Battery).
3.  **Inference (`inference.py`):**
    - Runs the trained models on new data streams.
4.  **Configuration (`config.py`):**
    - Centralized config (Hyperparams, Paths).

## Subsystems
- **Module A:** Engine (RUL Prediction)
- **Module B:** Brakes (Anomalies)
- **Module C:** Battery (Health)
