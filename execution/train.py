import sys
import os

# Fix path to include project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset
from config import Config
from data_loader import DataLoaderManager
from models.tft_model import EngineRULPredictor
from models.vae_model import BatteryVAE
from models.component_classifier import ComponentClassifier
from models.tire_model import TireClassifier

# --- MODULE A: ENGINE (RUL Prediction) ---
def train_engine_rul(dl_manager):
    print("\n=== Training Module A: Engine RUL (TFT) ===")
    df, features = dl_manager.load_cmapss()
    if df.empty:
        print("Skipping Module A (No Data)")
        return
    
    print(f"Engine Features: {len(features)}")
    training_data = EngineRULPredictor.create_dataset(df, feature_cols=features)
    train_dataloader = training_data.to_dataloader(train=True, batch_size=Config.BATCH_SIZE, num_workers=0)
    
    model = EngineRULPredictor(training_data)
    
    trainer = pl.Trainer(
        max_epochs=Config.EPOCHS,
        accelerator="auto",
        gradient_clip_val=0.1,
        default_root_dir=Config.MODEL_DIR
    )
    
    trainer.fit(model, train_dataloader)
    
    # Save manual checkpoint as well
    path = os.path.join(Config.MODEL_DIR, "tft_engine.pth")
    torch.save(model.state_dict(), path)
    print(f"Engine RUL model saved to {path}")

# --- MODULE B: BRAKES (Scania APS Classification) ---
def train_brakes_classifier(dl_manager):
    print("\n=== Training Module B: Brakes/APS (XGBoost) ===")
    X, y = dl_manager.load_scania()
    if X.empty:
        print("Skipping Module B (No Data)")
        return
        
    model = ComponentClassifier()
    model.train(X, y)
    model.save(os.path.join(Config.MODEL_DIR, "brakes_classifier.json"))

# --- MODULE C: BATTERY (Anomaly Detection VAE) ---
def train_battery_health(dl_manager):
    print("\n=== Training Module C: Battery Health (VAE) ===")
    df = dl_manager.load_battery()
    if df.empty:
        print("Skipping Module C (No Data)")
        return
        
    data_values = df.select_dtypes(include=['number']).values
    data_tensor = torch.tensor(data_values, dtype=torch.float32)
    input_dim = data_tensor.shape[1]
    
    seq_len = Config.SEQUENCE_LENGTH
    windows = []
    if len(data_tensor) > seq_len:
        for i in range(0, len(data_tensor) - seq_len, seq_len):
            windows.append(data_tensor[i:i+seq_len])
            
    if not windows:
        print("Not enough data for VAE")
        return

    windows = torch.stack(windows) # [Batch, Seq, Feat]
    
    dataset = TensorDataset(windows)
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    
    model = BatteryVAE(input_dim=input_dim, seq_len=seq_len).to(Config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    model.train()
    for epoch in range(Config.EPOCHS):
        total_loss = 0
        for batch in loader:
            x = batch[0].to(Config.DEVICE)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            
            # VAE Loss
            recon_loss = nn.MSELoss()(recon, x)
            kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 0.0001 * kld_loss 
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{Config.EPOCHS}, Loss: {total_loss/len(loader):.4f}")

    path = os.path.join(Config.MODEL_DIR, "vae_battery.pth")
    torch.save(model.state_dict(), path)
    print(f"Battery VAE model saved to {path}")

# --- MODULE D: TIRES (Synthetic RF Classification) ---
def train_tires_classifier(dl_manager):
    print("\n=== Training Module D: Tires (Random Forest) ===")
    df, y = dl_manager.generate_synthetic_tires()
    
    model = TireClassifier()
    model.train(df, y)
    model.save()

def main():
    print("Initializing Data Loader...")
    dl = DataLoaderManager()
    
    train_engine_rul(dl)
    train_brakes_classifier(dl)
    train_battery_health(dl)
    train_tires_classifier(dl)
    
    print("\nAll training steps completed.")

if __name__ == "__main__":
    main()
