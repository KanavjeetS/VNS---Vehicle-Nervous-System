import os
import torch

class Config:
    # Root Directory
    ROOT_DIR = r"D:\digital twin model"
    
    # Data Paths
    CMAPSS_PATH = os.path.join(ROOT_DIR, "cmapss", "train_FD001.txt")
    SCANIA_PATH = os.path.join(ROOT_DIR, "scania", "aps_failure_training_set.csv")
    BATTERY_PATH = os.path.join(ROOT_DIR, "battery", "battery_data.csv")
    CAN_BUS_PATH = os.path.join(ROOT_DIR, "can_bus", "normal.csv")
    
    # Checkpoints
    MODEL_DIR = os.path.join(ROOT_DIR, "saved_models")
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.001
    
    # Data specific configs
    SEQUENCE_LENGTH = 50 # For time series models
    
    @staticmethod
    def print_config():
        print(f"Project Root: {Config.ROOT_DIR}")
        print(f"Device: {Config.DEVICE}")
        print(f"Batch Size: {Config.BATCH_SIZE}")

if __name__ == "__main__":
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    Config.print_config()
