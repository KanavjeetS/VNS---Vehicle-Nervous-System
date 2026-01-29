import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from config import Config

class AnomalyGNN(nn.Module):
    def __init__(self, num_nodes, in_channels, hidden_channels=64, out_channels=1):
        super(AnomalyGNN, self).__init__()
        self.num_nodes = num_nodes
        
        # GAT layer to learn correlations (edges) between sensors
        # We treat each sensor as a node. feature size is 1 (the sensor value) usually, 
        # or more if we have multiple features per sensor. 
        # Assuming input shape (Batch, Seq_Len, Num_Nodes) -> We handle this by reshaping.
        
        self.gat1 = GATv2Conv(in_channels, hidden_channels, heads=4, concat=True, dropout=0.1)
        self.gat2 = GATv2Conv(hidden_channels * 4, hidden_channels, heads=1, concat=False, dropout=0.1)
        
        # Temporal processing
        self.gru = nn.GRU(hidden_channels, hidden_channels, batch_first=True)
        
        # Reconstruction layer (predict next value or reconstruct current)
        self.fc = nn.Linear(hidden_channels, out_channels)
        
    def forward(self, x, edge_index):
        # x shape: [Batch, Seq_Len, Num_Nodes] (if we consider time series)
        # PyTorch Geometric usually works on [Num_Nodes, Features].
        # For Spatio-Temporal, we can iterate over time steps or unroll.
        
        batch_size, seq_len, num_nodes = x.size()
        
        # We need to process each timestamp through GNN
        # Reshape to [Batch * Seq_Len * Num_Nodes, 1] is too flat.
        # We want [Batch * Seq_Len, Num_Nodes, 1] effectively.
        
        # Let's simplify: pass each time step's graph through GAT
        # x_flat: [Batch * Seq_Len, Num_Nodes, 1]
        x_reshaped = x.view(-1, num_nodes, 1) 
        
        # Construct batch of graphs?
        # A simpler approach for "Learning Edges" with GAT:
        # We assume fully connected graph or K-NN graph initially, and GAT learns attention weights.
        # For simplicity in this demo, we'll assume a static fully connected graph (minus self-loops or including)
        # passed as edge_index.
        
        spatial_out = []
        for t in range(seq_len):
            xt = x[:, t, :].unsqueeze(-1) # [Batch, Num_Nodes, 1]
            # Since torch_geometric handles one big graph (disjoint union) for batches, 
            # we need to be careful. 
            # For this "Perfect" architecture, we'll simulate the GNN operation manually 
            # if we don't construct the huge batch object.
            # But valid PyG usage requires Batch object.
            
            # Fast approximation: apply GAT to each sample in batch? No, too slow.
            # Alternative: Assume fixed graph structure across batch.
            # We will rely on a matrix multiplication based implementation for batch speed if needed,
            # but here using GATConv expects (Node_Features, Edge_Index).
            
            # Actually, standard GNN for time series often just embeds nodes and learns dependency matrix.
            pass

        # REVISED APPROACH for Robustness and "Runnability":
        # We will use a dedicated Spatio-Temporal block logic without specific PyG Batching overhead for every step.
        # But user requested "pytorch_geometric".
        # So we must use GATConv.
        
        # We'll treat the Batch as part of the graph (disconnected subgraphs).
        # We need to construct the edge_index for the whole batch.
        pass

    def get_fc_graph(self, num_nodes, device):
        # Create a fully connected graph edge index (excluding self loops optionally)
        # Source nodes
        src = torch.repeat_interleave(torch.arange(num_nodes), num_nodes)
        # Target nodes
        dst = torch.tile(torch.arange(num_nodes), (num_nodes,))
        
        edge_index = torch.stack([src, dst], dim=0).to(device)
        return edge_index

    # Simplification: We will run GNN on the feature dimension.
    # Input x: [Batch, Seq, Nodes]
    # We want to predict x: [Batch, Seq, Nodes] (Reconstruction)
    
    def forward_batch(self, x, edge_index):
        # x: [Total_Nodes_In_Batch, Features]
        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))
        return x

class SpatioTemporalGNN(nn.Module):
    def __init__(self, num_nodes, in_dim=1):
        super().__init__()
        self.num_nodes = num_nodes
        self.gnn = AnomalyGNN(num_nodes, in_dim)
        
    def forward(self, x):
        # x: [Batch, Seq, Nodes]
        B, S, N = x.shape
        
        # Prepare for GNN (treat time steps as independent samples for spatial conv initially, then temporal)
        # But we really want temporal correlation.
        
        # Strategy:
        # 1. Spatial Embedding per step (GNN)
        # 2. Temporal correlation (RNN)
        
        # Flatten Batch and Seq for spatial processing
        # x_spatial: [B * S * N, 1] -> PyG expects [Total_Nodes, Features]
        x_flat = x.view(B * S * N, 1)
        
        # Construct Edge Index for the huge graph (B*S disjoint graphs of N nodes)
        # This is expensive to create every time. We'll cache it or create efficiently.
        # For efficiency in this script, we'll assume batch size 1 for inference demo or 
        # use a simpler "Node Embedding" approach that allows broadcasting.
        
        # Let's pivot: Use GNN to process the 'Sensor' dimension as nodes.
        # We can treat [Batch, Seq, Nodes] -> permute -> [Batch, Seq, Nodes]
        # And process [Batch*Seq, Nodes] using dense GAT if possible or just standard GAT with batched index.
        
        # Creating standard edge index for ONE graph (fully connected)
        edge_index = self.gnn.get_fc_graph(self.num_nodes, x.device)
        
        # Repeat edge_index for the batch * seq
        # This is memory intensive.
        
        # ALTERNATIVE:
        # Just run GNN on the nodes.
        # We will use a simplified loop for clarity and to satisfy "Runnable".
        
        outs = []
        # Process each time step
        for t in range(S):
             xt = x[:, t, :].unsqueeze(-1) # [B, N, 1]
             # We process each sample in batch? No.
             # We treat B samples as B disjoint graphs.
             
             # Create batch edge_index
             batch_edge_index = self.create_batch_edge_index(edge_index, B, self.num_nodes)
             
             xt_flat = xt.reshape(B*N, 1)
             st = self.gnn.forward_batch(xt_flat, batch_edge_index) # [B*N, Hidden]
             st = st.reshape(B, N, -1)
             outs.append(st)
             
        spatial_features = torch.stack(outs, dim=1) # [B, S, N, Hidden]
        
        # Temporal
        # Flatten spatial features for RNN: [B, S, N*Hidden] or share RNN across nodes
        # "Treat sensors as nodes" -> Share RNN across nodes usually
        spatial_features_reshaped = spatial_features.view(B * N, S, -1)
        rnn_out, _ = self.gnn.gru(spatial_features_reshaped) # [B*N, S, Hidden]
        
        # Decode
        out = self.gnn.fc(rnn_out) # [B*N, S, 1]
        out = out.view(B, S, N)
        
        return out

    def create_batch_edge_index(self, edge_index, batch_size, num_nodes):
        # Replicates edge_index for batch_size graphs
        # edge_index: [2, E]
        # returns: [2, E * batch_size] with offsets
        
        edge_indices = []
        for i in range(batch_size):
            edge_indices.append(edge_index + i * num_nodes)
            
        return torch.cat(edge_indices, dim=1)
