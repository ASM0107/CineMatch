import pandas as pd
import os
import requests
import zipfile
from io import BytesIO

class DataLoader:
    def __init__(self, data_dir='data', dataset_name='small'):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.urls = {
            'small': 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip',
            '1m': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
            '20m': 'https://files.grouplens.org/datasets/movielens/ml-20m.zip'
        }
        
    def download_data(self):
        url = self.urls.get(self.dataset_name)
        if not url:
            raise ValueError(f"Dataset {self.dataset_name} not supported.")
            
        zip_name = url.split('/')[-1]
        folder_name = zip_name.replace('.zip', '')
        dataset_path = os.path.join(self.data_dir, folder_name)
        
        if os.path.exists(dataset_path):
            print(f"Dataset {self.dataset_name} already exists at {dataset_path}.")
            return dataset_path
            
        print(f"Downloading {self.dataset_name} dataset from {url}...")
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        print(f"Extracting {zip_name} (This may take a while for 20M)...")
        with zipfile.ZipFile(BytesIO(response.content)) as z:
            z.extractall(self.data_dir)
            
        print("Download and extraction complete.")
        return dataset_path

    def load_data(self):
        dataset_path = self.download_data()
        
        print(f"Loading {self.dataset_name} datasets into memory (Memory Optimized)...")
        if self.dataset_name == '1m':
            movies = pd.read_csv(os.path.join(dataset_path, 'movies.dat'), sep='::', engine='python', 
                                 names=['movieId', 'title', 'genres'], encoding='latin-1')
            ratings = pd.read_csv(os.path.join(dataset_path, 'ratings.dat'), sep='::', engine='python',
                                  names=['userId', 'movieId', 'rating', 'timestamp'],
                                  dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32', 'timestamp': 'int32'})
            tags = pd.DataFrame()
        elif self.dataset_name == '20m':
            movies = pd.read_csv(os.path.join(dataset_path, 'movies.csv'))
            # Memory efficient loading for 20M
            ratings = pd.read_csv(os.path.join(dataset_path, 'ratings.csv'),
                                  dtype={'userId': 'int32', 'movieId': 'int32', 'rating': 'float32', 'timestamp': 'int32'})
            try:
                tags = pd.read_csv(os.path.join(dataset_path, 'tags.csv'), 
                                   dtype={'userId': 'int32', 'movieId': 'int32', 'timestamp': 'int32'})
            except FileNotFoundError:
                tags = pd.DataFrame()
        else:
            movies = pd.read_csv(os.path.join(dataset_path, 'movies.csv'))
            ratings = pd.read_csv(os.path.join(dataset_path, 'ratings.csv'))
            try:
                tags = pd.read_csv(os.path.join(dataset_path, 'tags.csv'))
            except FileNotFoundError:
                tags = pd.DataFrame()
                
        print(f"Loaded {len(ratings):,} interactions across {len(movies):,} movies.")
        return movies, ratings, tags
