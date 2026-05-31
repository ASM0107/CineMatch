import argparse
import pandas as pd
from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
try:
    from src.recommenders.lightfm_recommender import LightFMRecommender
except ImportError:
    pass
from surprise import Reader, Dataset

def train_pipeline(tune_hyperparams=False, use_lightfm=False, dataset_size='small'):
    print(f"Starting ML Pipeline for CineMatch (Dataset: {dataset_size})...")
    
    loader = DataLoader(dataset_name=dataset_size)
    movies, ratings, tags = loader.load_data()
    
    cleaner = DataCleaner()
    clean_ratings = cleaner.clean_ratings(ratings)
    clean_movies = cleaner.clean_movies(movies, tags)
    
    pop_stats = cleaner.compute_popularity(clean_ratings)
    
    import os
    if not os.path.exists('models'):
        os.makedirs('models')
    pop_stats.to_csv('models/popularity.csv', index=False)
    
    cb_recommender = ContentBasedRecommender()
    cb_recommender.fit(clean_movies)
    
    cf_recommender = CollaborativeRecommender()
    cf_recommender.fit(clean_ratings, perform_tuning=tune_hyperparams)
    
    if use_lightfm:
        lfm = LightFMRecommender()
        lfm.fit(clean_ratings, clean_movies)
    
    # Evaluate SVD
    print("\n--- Evaluating Collaborative Filtering (SVD) ---")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(clean_ratings[['userId', 'movieId', 'rating']], reader)
    from src.recommenders.evaluator import Evaluator
    evaluator = Evaluator(cf_recommender.algo, data)
    metrics = evaluator.evaluate()
    
    print("\nPipeline completed successfully.")
    print(f"Final Metrics: {metrics}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CineMatch CLI")
    parser.add_argument('--train', action='store_true', help='Run training pipeline')
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning for SVD')
    parser.add_argument('--lightfm', action='store_true', help='Train LightFM model as well')
    parser.add_argument('--dataset', type=str, default='small', help='Dataset size: small, 1m, 20m')
    args = parser.parse_args()
    
    if args.train:
        train_pipeline(tune_hyperparams=args.tune, use_lightfm=args.lightfm, dataset_size=args.dataset)
    else:
        print("Use --train to run the training pipeline. To start the app, run `streamlit run src/app/streamlit_app.py`")
