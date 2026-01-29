# Layer 3: Execution (The Workers)

This folder contains deterministic Python scripts that perform the heavy lifting.

## Core Modules
1.  **Data Loader (`data_loader.py`):**
    - Handles data digestion for Engine (C-MAPSS), Brakes (Scania), and Battery.
    - **NEW:** Generates synthetic data for Tires.
2.  **Training (`train.py`):**
    - Trains 4 distinct models corresponding to the vehicle subsystems.
3.  **Inference (`inference.py`):**
    - Runs the trained models on new data streams.
4.  **Configuration (`config.py`):**
    - Centralized config (Hyperparams, Paths).

## 4-Category Constraint
- **Module A:** Engine (RUL Prediction)
- **Module B:** Brakes (Anomalies)
- **Module C:** Battery (Health)
- **Module D:** Tires (Wear/Pressure)
