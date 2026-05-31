import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
import joblib

class NCFDataset(Dataset):
    def __init__(self, user_inputs, item_inputs, labels):
        self.user_inputs = torch.tensor(user_inputs, dtype=torch.long)
        self.item_inputs = torch.tensor(item_inputs, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.user_inputs)

    def __getitem__(self, idx):
        return self.user_inputs[idx], self.item_inputs[idx], self.labels[idx]

class NCFModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64, layers=[128, 64, 32, 16]):
        super(NCFModel, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        self.fc_layers = nn.Sequential(
            nn.Linear(embedding_dim * 2, layers[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(layers[0], layers[1]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(layers[1], layers[2]),
            nn.ReLU(),
            nn.Linear(layers[2], layers[3]),
            nn.ReLU(),
            nn.Linear(layers[3], 1),
            nn.Sigmoid() 
        )

    def forward(self, user_indices, item_indices):
        user_emb = self.user_embedding(user_indices)
        item_emb = self.item_embedding(item_indices)
        vector = torch.cat([user_emb, item_emb], dim=-1)
        return self.fc_layers(vector).squeeze()

class NeuralCollaborativeFiltering:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.model = None
        self.user_map = {}
        self.item_map = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def fit(self, ratings_df, epochs=5, batch_size=512, lr=0.001):
        print("Training Deep Neural Collaborative Filtering (NCF)...")
        users = ratings_df['userId'].unique()
        items = ratings_df['movieId'].unique()
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {i: idx for idx, i in enumerate(items)}
        
        u_inputs = ratings_df['userId'].map(self.user_map).values
        i_inputs = ratings_df['movieId'].map(self.item_map).values
        
        labels = ratings_df['interaction_score'].values if 'interaction_score' in ratings_df.columns else ratings_df['rating'].values / 5.0
        
        dataset = NCFDataset(u_inputs, i_inputs, labels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        self.model = NCFModel(len(users), len(items)).to(self.device)
        criterion = nn.MSELoss()
            
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for u, i, l in loader:
                u, i, l = u.to(self.device), i.to(self.device), l.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(u, i)
                loss = criterion(outputs, l)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"NCF Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")
            
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        torch.save(self.model.state_dict(), os.path.join(self.model_dir, 'ncf_model.pth'))
        joblib.dump({'user_map': self.user_map, 'item_map': self.item_map}, os.path.join(self.model_dir, 'ncf_mappings.pkl'))
        print("NCF trained and saved.")
