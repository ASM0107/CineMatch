import os
import urllib.request
import zipfile
import pandas as pd

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.dataset_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
        self.zip_path = os.path.join(data_dir, "ml-latest-small.zip")
        self.extracted_dir = os.path.join(data_dir, "ml-latest-small")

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
            print("Dataset already exists.")

    def load_data(self):
        self.download_and_extract()
        movies_path = os.path.join(self.extracted_dir, "movies.csv")
        ratings_path = os.path.join(self.extracted_dir, "ratings.csv")
        tags_path = os.path.join(self.extracted_dir, "tags.csv")

        movies = pd.read_csv(movies_path)
        ratings = pd.read_csv(ratings_path)
        
        tags = pd.DataFrame()
        if os.path.exists(tags_path):
            tags = pd.read_csv(tags_path)

        return movies, ratings, tags
