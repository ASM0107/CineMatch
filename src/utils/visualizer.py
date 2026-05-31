import pandas as pd
import numpy as np
try:
    import umap
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    pass

class EmbeddingVisualizer:
    def __init__(self):
        pass
        
    def plot_umap(self, embeddings, labels, title="UMAP Projection of Embbdings"):
        try:
            reducer = umap.UMAP(random_state=42)
            embedding_2d = reducer.fit_transform(embeddings)
            
            plt.figure(figsize=(10, 8))
            sns.scatterplot(
                x=embedding_2d[:, 0], 
                y=embedding_2d[:, 1], 
                hue=labels,
                palette="viridis",
                legend="full",
                alpha=0.7
            )
            plt.title(title)
            plt.savefig("models/umap_visualization.png")
            print("UMAP visualization saved to models/umap_visualization.png")
        except Exception as e:
            print("UMAP visualization failed (missing packages or data).", e)
