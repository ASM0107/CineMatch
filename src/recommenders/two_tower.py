import torch
import pandas as pd
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

class TwoTowerRetrieval:
    def __init__(self):
        """
        Simulates a Two-Tower Deep Learning Retrieval Architecture.
        Uses FAISS (Facebook AI Similarity Search) for blazingly fast Approximate Nearest Neighbor (ANN) search.
        """
        self.index = None
        self.item_ids = []
        
    def build_index(self, item_embeddings_df):
        if faiss is None:
            print("FAISS not installed, skipping advanced ANN index.")
            return
            
        print("Building FAISS Index for ANN Retrieval...")
        # Assume item_embeddings_df has 'movieId' and 'embedding' columns
        dim = len(item_embeddings_df.iloc[0]['embedding'])
        self.index = faiss.IndexFlatIP(dim) # Inner Product
        
        embeddings = np.stack(item_embeddings_df['embedding'].values).astype('float32')
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.item_ids = item_embeddings_df['movieId'].tolist()
        
    def search(self, user_embedding, top_k=100):
        if self.index is None:
            return []
        user_emb = np.array(user_embedding, dtype='float32').reshape(1, -1)
        faiss.normalize_L2(user_emb)
        distances, indices = self.index.search(user_emb, top_k)
        return [self.item_ids[i] for i in indices[0] if i < len(self.item_ids)]
