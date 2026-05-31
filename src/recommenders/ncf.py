import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import os
import joblib
from torch.cuda.amp import autocast, GradScaler
import random
from sklearn.model_selection import train_test_split

class NCFDataset(Dataset):
    def __init__(self, user_inputs, item_inputs, labels, num_items, neg_ratio=4):
        self.user_inputs = torch.tensor(user_inputs, dtype=torch.long)
        self.item_inputs = torch.tensor(item_inputs, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        
        self.num_items = num_items
        self.neg_ratio = neg_ratio
        
        # Build user history for fast negative sampling
        self.user_history = {}
        for u, i in zip(user_inputs, item_inputs):
            if u not in self.user_history:
                self.user_history[u] = set()
            self.user_history[u].add(i)

        self.generate_negatives()
        
    def generate_negatives(self):
        """Generates random negatives and hard negatives."""
        print(f"Generating {self.neg_ratio}x Negative Samples...")
        neg_users, neg_items, neg_labels = [], [], []
        
        for u, i in zip(self.user_inputs.tolist(), self.item_inputs.tolist()):
            for _ in range(self.neg_ratio):
                neg_i = random.randint(0, self.num_items - 1)
                while neg_i in self.user_history[u]:
                    neg_i = random.randint(0, self.num_items - 1)
                neg_users.append(u)
                neg_items.append(neg_i)
                neg_labels.append(0.0) # Explicitly negative
                
        # Concat positive and negative samples
        self.all_users = torch.cat([self.user_inputs, torch.tensor(neg_users, dtype=torch.long)])
        self.all_items = torch.cat([self.item_inputs, torch.tensor(neg_items, dtype=torch.long)])
        self.all_labels = torch.cat([self.labels, torch.tensor(neg_labels, dtype=torch.float32)])

    def __len__(self):
        return len(self.all_users)

    def __getitem__(self, idx):
        return self.all_users[idx], self.all_items[idx], self.all_labels[idx]

class NCFModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64, layers=[128, 64, 32, 16], dropout_rate=0.2):
        super(NCFModel, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # Xavier initialization to prevent vanishing gradients
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        
        # Advanced Multi-Layer Perceptron (MLP) with Dropout Regularization
        self.fc_layers = nn.Sequential(
            nn.Linear(embedding_dim * 2, layers[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(layers[0], layers[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(layers[1], layers[2]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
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

    def fit(self, ratings_df, epochs=20, batch_size=2048, lr=0.001, weight_decay=1e-5, dropout_rate=0.2, neg_ratio=4):
        print(f"Training Deep NCF on {self.device} | AMP Enabled | Dropout: {dropout_rate} | L2: {weight_decay} | NegRatio: {neg_ratio}")
        
        # Split for Early Stopping (80/20)
        train_df, val_df = train_test_split(ratings_df, test_size=0.2, random_state=42)
        
        users = ratings_df['userId'].unique()
        items = ratings_df['movieId'].unique()
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {i: idx for idx, i in enumerate(items)}
        
        num_users = len(users)
        num_items = len(items)
        
        u_train = train_df['userId'].map(self.user_map).values
        i_train = train_df['movieId'].map(self.item_map).values
        l_train = train_df['interaction_score'].values if 'interaction_score' in train_df.columns else train_df['rating'].values / 5.0
        
        train_dataset = NCFDataset(u_train, i_train, l_train, num_items, neg_ratio)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        
        u_val = val_df['userId'].map(self.user_map).values
        i_val = val_df['movieId'].map(self.item_map).values
        l_val = val_df['interaction_score'].values if 'interaction_score' in val_df.columns else val_df['rating'].values / 5.0
        val_dataset = NCFDataset(u_val, i_val, l_val, num_items, neg_ratio=1)
        val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False)
        
        self.model = NCFModel(num_users, num_items, dropout_rate=dropout_rate).to(self.device)
        criterion = nn.MSELoss()
            
        # Weight decay for embedding regularization
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Learning Rate Scheduling (ReduceLROnPlateau)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
        
        # Mixed Precision Training
        scaler = GradScaler()
        
        best_val_loss = float('inf')
        patience = 4
        patience_counter = 0
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            
        checkpoint_path = os.path.join(self.model_dir, 'ncf_best_model.pth')
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            for u, i, l in train_loader:
                u, i, l = u.to(self.device), i.to(self.device), l.to(self.device)
                
                optimizer.zero_grad()
                
                with autocast():
                    outputs = self.model(u, i)
                    loss = criterion(outputs, l)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item()
                
            train_loss = total_loss / len(train_loader)
            
            # Validate
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for u, i, l in val_loader:
                    u, i, l = u.to(self.device), i.to(self.device), l.to(self.device)
                    with autocast():
                        outputs = self.model(u, i)
                        loss = criterion(outputs, l)
                    val_loss += loss.item()
            
            val_loss = val_loss / len(val_loader)
            scheduler.step(val_loss)
            
            print(f"NCF Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            # Checkpoint and Early Stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), checkpoint_path)
                joblib.dump({'user_map': self.user_map, 'item_map': self.item_map}, os.path.join(self.model_dir, 'ncf_mappings.pkl'))
                print(f"--> Saved best model checkpoint (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered. Restoring best model...")
                    break
                    
        self.model.load_state_dict(torch.load(checkpoint_path))
        print("Advanced NCF Training Complete.")
