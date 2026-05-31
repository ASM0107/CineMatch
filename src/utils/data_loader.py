import os
import urllib.request
import zipfile
import pandas as pd

class DataLoader:
    def __init__(self, dataset_name='small', data_dir='data'):
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        
        if dataset_name == 'small':
            self.dataset_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
            self.folder_name = "ml-latest-small"
        elif dataset_name == '1m':
            self.dataset_url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
            self.folder_name = "ml-1m"
        elif dataset_name == '20m':
            self.dataset_url = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"
            self.folder_name = "ml-20m"
        else:
            raise ValueError("Unsupported dataset. Choose 'small', '1m', or '20m'.")
            
        self.zip_path = os.path.join(data_dir, f"{self.folder_name}.zip")
        self.extracted_dir = os.path.join(data_dir, self.folder_name)

    def download_and_extract(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        if not os.path.exists(self.extracted_dir):
            print(f"Downloading dataset from {self.dataset_url}...")
            urllib.request.urlretrieve(self.dataset_url, self.zip_path)
            print("Extracting dataset...")
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            print("Download and extraction complete.")
        else:
            print(f"Dataset {self.dataset_name} already exists.")

    def load_data(self):
        self.download_and_extract()
        
        # ML-1M uses different delimiters
        if self.dataset_name == '1m':
            movies_path = os.path.join(self.extracted_dir, "movies.dat")
            ratings_path = os.path.join(self.extracted_dir, "ratings.dat")
            movies = pd.read_csv(movies_path, sep='::', engine='python', encoding='latin-1', names=['movieId', 'title', 'genres'])
            ratings = pd.read_csv(ratings_path, sep='::', engine='python', names=['userId', 'movieId', 'rating', 'timestamp'])
            tags = pd.DataFrame() # ml-1m has no tags
        else:
            movies_path = os.path.join(self.extracted_dir, "movies.csv")
            ratings_path = os.path.join(self.extracted_dir, "ratings.csv")
            tags_path = os.path.join(self.extracted_dir, "tags.csv")

            movies = pd.read_csv(movies_path)
            ratings = pd.read_csv(ratings_path)
            
            tags = pd.DataFrame()
            if os.path.exists(tags_path):
                tags = pd.read_csv(tags_path)

        return movies, ratings, tags
