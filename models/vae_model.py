import torch
import torch.nn as nn
from config import Config

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers=1):
        super(Encoder, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        # x: [Batch, Seq, Feat]
        _, (h_n, _) = self.lstm(x) # h_n: [Layers, Batch, Hidden]
        h_last = h_n[-1]
        
        mu = self.fc_mu(h_last)
        logvar = self.fc_logvar(h_last)
        return mu, logvar

class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim, seq_len, num_layers=1):
        super(Decoder, self).__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(latent_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # We repeat the latent vector for each time step or use it as initial state
        # Here we repeat it as input for simplicity and robustness
        
    def forward(self, z):
        # z: [Batch, Latent]
        batch_size = z.size(0)
        
        # Repeat z for sequence length: [Batch, Seq, Latent]
        z_repeated = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        output, _ = self.lstm(z_repeated)
        prediction = self.fc(output) # [Batch, Seq, Output]
        return prediction

class BatteryVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, latent_dim=16, seq_len=Config.SEQUENCE_LENGTH):
        super(BatteryVAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim, seq_len)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar

    def calculate_soh(self, x):
        """
        Calculates State of Health based on reconstruction error.
        Lower error = Higher SoH.
        This is a heuristic/learned mapping.
        """
        self.eval()
        with torch.no_grad():
            recon, _, _ = self(x)
            mse = torch.mean((x - recon) ** 2, dim=(1, 2))
            
            # Simple linear mapping for demonstration: 
            # SoH = 100 - (MSE * factor)
            # In practice, this requires calibration with failed batteries.
            # We assume MSE < 0.1 is healthy (100%), MSE > 1.0 is dead.
            
            soh = 100.0 * torch.exp(-mse * 5.0) # Exponential decay
            return soh
