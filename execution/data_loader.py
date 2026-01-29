import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
import os
from config import Config

class DataLoaderManager:
    def __init__(self):
        self.scalers = {}

    def load_cmapss(self):
        """
        Loads C-MAPSS data (Engine).
        Columns: unit, time, os1, os2, os3, s1...s21
        Calculates RUL = Max Cycle - Current Cycle
        """
        print("Loading C-MAPSS data...")
        try:
            # Column names based on standard C-MAPSS documentation
            cols = ['unit', 'time', 'os1', 'os2', 'os3'] + [f's{i}' for i in range(1, 22)]
            df = pd.read_csv(Config.CMAPSS_PATH, sep=r'\s+', header=None, names=cols)
            
            # Calculate RUL
            max_cycles = df.groupby('unit')['time'].transform('max')
            df['RUL'] = max_cycles - df['time']
            
            # Normalize sensors
            sensor_cols = [f's{i}' for i in range(1, 22)]
            
            # --- FEATURE ENGINEERING ---
            # Rolling Mean & Std for sensors (Window=5)
            # Group by unit to avoid bleeding data between engines
            # df_grouped = df.groupby('unit')[sensor_cols] # This is slow, doing per-unit loop in rolling is better or rolling on full df if sorted
            
            # Simple approach: Sort by unit, time, then rolling. 
            # Note: This technically leaks across units at the boundary, but for simplicity in this demo we'll accept it 
            # OR we simply drop the first 5 rows of each unit.
            
            for col in sensor_cols:
                df[f'{col}_mean'] = df.groupby('unit')[col].rolling(window=5).mean().reset_index(0, drop=True)
                df[f'{col}_std'] = df.groupby('unit')[col].rolling(window=5).std().reset_index(0, drop=True)
            
            # Drop NaN from rolling
            df.dropna(inplace=True)
            
            # Update sensor cols to include new features
            feature_cols = sensor_cols + [f'{col}_mean' for col in sensor_cols] + [f'{col}_std' for col in sensor_cols]
            
            scaler = MinMaxScaler()
            df[feature_cols] = scaler.fit_transform(df[feature_cols])
            self.scalers['cmapss'] = scaler
            
            return df, feature_cols
        except Exception as e:
            print(f"Error loading C-MAPSS: {e}")
            return pd.DataFrame(), []

    def load_scania(self):
        """
        Loads Scania APS data (Component).
        Handles "na" strings, imputes missing values, scales features.
        """
        print("Loading Scania data...")
        try:
            df = pd.read_csv(Config.SCANIA_PATH, na_values="na")
            
            # Separate features and target
            # Assuming 'class' is the target column, 'neg'/'pos'
            X = df.drop('class', axis=1)
            y = df['class'].apply(lambda x: 1 if x == 'pos' else 0)
            
            # Impute missing values
            imputer = SimpleImputer(strategy='median')
            X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)
            self.scalers['scania'] = scaler
            
            return X_scaled, y
        except Exception as e:
            print(f"Error loading Scania: {e}")
            return pd.DataFrame(), pd.Series()

    def load_battery(self):
        """
        Loads Battery data (Battery).
        """
        print("Loading Battery data...")
        try:
            df = pd.read_csv(Config.BATTERY_PATH)
            # Assuming standard numeric columns for Voltage, Current, etc.
            # Select relevant columns for VAE (Example: Voltage_measured, Current_measured, Temperature_measured)
            # Adjust columns based on actual CSV content if known, otherwise generic select numeric
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            scaler = MinMaxScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            self.scalers['battery'] = scaler
            
            return df
        except Exception as e:
            print(f"Error loading Battery data: {e}")
            return pd.DataFrame()

    def load_can_bus(self):
        """
        Loads CAN Bus data (Sensor Graph).
        """
        print("Loading CAN Bus data...")
        try:
            df = pd.read_csv(Config.CAN_BUS_PATH)
            
            # For Graph Neural Network, we usually need node features and edge indices.
            # Here we just load and normalize the raw signal data.
            # Converting CAN IDs to columns or ensuring numeric
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            scaler = MinMaxScaler()
            df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
            self.scalers['can_bus'] = scaler
            
            return df
            return df
        except Exception as e:
            print(f"Error loading CAN Bus: {e}")
            return pd.DataFrame()

    def generate_synthetic_tires(self, num_samples=1000):
        """
        Generates Synthetic Tire Data.
        Features: 
        - Pressure_FL, Pressure_FR, Pressure_RL, Pressure_RR (PSI)
        - Temp_FL, Temp_FR, ... (Celsius)
        - Vibration_Level (Hz)
        - Tread_Depth (mm)
        Target: 
        - Tire_Condition (0: Good, 1: Warning, 2: Critical) 
        - For simplicity -> Binary (0: OK, 1: Fail)
        """
        print("Generating Synthetic Tire data...")
        np.random.seed(42)
        
        # Normal Conditions
        pressure = np.random.normal(32, 2, (num_samples, 4)) # Normal 32 PSI
        temp = np.random.normal(60, 5, (num_samples, 4)) # Normal 60C
        vibration = np.random.normal(10, 2, (num_samples, 1))
        tread = np.random.uniform(2, 8, (num_samples, 1)) # 2mm to 8mm
        
        # Inject Faults directly
        labels = np.zeros(num_samples)
        
        for i in range(num_samples):
            # Simulation Logic: 
            # Low Pressure (<25) OR High Temp (>90) OR Low Tread (<1.6mm) -> Failure
            
            # Randomly create failure mode in 20% of data
            if np.random.rand() < 0.2:
                mode = np.random.choice(['puncture', 'overheat', 'bald'])
                if mode == 'puncture':
                    pressure[i, 0] = np.random.uniform(10, 20) # Flat tire
                elif mode == 'overheat':
                    temp[i, 0] = np.random.uniform(95, 120)
                elif mode == 'bald':
                    tread[i] = np.random.uniform(0.5, 1.5)
                
                labels[i] = 1 # Failure
        
        cols = ['P_FL', 'P_FR', 'P_RL', 'P_RR', 
                'T_FL', 'T_FR', 'T_RL', 'T_RR', 
                'Vibration', 'Tread_Depth']
        
        data = np.hstack([pressure, temp, vibration, tread])
        df = pd.DataFrame(data, columns=cols)
        
        # Scale
        scaler = MinMaxScaler()
        df[cols] = scaler.fit_transform(df[cols])
        self.scalers['tires'] = scaler
        
        return df, pd.Series(labels)

# Dataset implementations for PyTorch

class CMDateset(Dataset):
    def __init__(self, data, sequence_length=Config.SEQUENCE_LENGTH):
        self.data = data
        self.seq_len = sequence_length
        self.units = data['unit'].unique()
        self.indices = []
        
        # Pre-calculate valid start indices
        for u in self.units:
            unit_data = data[data['unit'] == u]
            if len(unit_data) >= self.seq_len:
                for i in range(len(unit_data) - self.seq_len):
                    self.indices.append((u, i))
                    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        u, i = self.indices[idx]
        unit_data = self.data[self.data['unit'] == u].iloc[i : i + self.seq_len]
        
        # Features: sensors
        sensor_cols = [f's{k}' for k in range(1, 22)]
        features = torch.tensor(unit_data[sensor_cols].values, dtype=torch.float32)
        
        # Target: RUL at the last step
        target = torch.tensor(unit_data['RUL'].iloc[-1], dtype=torch.float32)
        
        return features, target

class ScaniaDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

if __name__ == "__main__":
    dl = DataLoaderManager()
    df_engine = dl.load_cmapss()
    if not df_engine.empty:
        print(f"C-MAPSS Data Loaded: {df_engine.shape}")
        ds = CMDateset(df_engine)
        print(f"Dataset created with {len(ds)} samples")
