import argparse
import pandas as pd
import os
from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
from src.recommenders.ncf import NeuralCollaborativeFiltering
from src.recommenders.xgboost_ranker import XGBoostRanker
try:
    from src.recommenders.lightfm_recommender import LightFMRecommender
except ImportError:
    pass
from surprise import Reader, Dataset

def train_pipeline(tune_hyperparams=False, use_dl=False, dataset_size='small'):
    print(f"Starting Enterprise ML Training Pipeline (Dataset: {dataset_size})...")
    
    loader = DataLoader(dataset_name=dataset_size)
    movies, ratings, tags = loader.load_data()
    
    # Aggressive noise filtering required for ML-20M scalability
    cleaner = DataCleaner(min_user_ratings=20, min_movie_ratings=10)
    clean_ratings = cleaner.clean_ratings(ratings)
    clean_movies = cleaner.clean_movies(movies, tags)
    
    implicit_ratings = cleaner.generate_implicit_feedback(clean_ratings, clean_movies)
    pop_stats = cleaner.compute_popularity(implicit_ratings)
    
    if not os.path.exists('models'):
        os.makedirs('models')
    pop_stats.to_csv('models/popularity.csv', index=False)
    
    cb_recommender = ContentBasedRecommender()
    cb_recommender.fit(clean_movies)
    
    cf_recommender = CollaborativeRecommender()
    # Avoid .copy() to save RAM on 20M dataset
    implicit_ratings['rating'] = implicit_ratings['interaction_score'] * 5.0
    
    if dataset_size == '20m':
        print("Sampling 2.5 million ratings for Surprise SVD to prevent RAM exhaustion...")
        cf_recommender.fit(implicit_ratings.sample(n=2500000, random_state=42), perform_tuning=tune_hyperparams)
    else:
        cf_recommender.fit(implicit_ratings, perform_tuning=tune_hyperparams)
    
    if use_dl:
        # Scale hyperparams based on dataset size (e.g., 20M needs much larger batches)
        batch_size = 4096 if dataset_size == '20m' else 1024
        epochs = 15 if dataset_size == '20m' else 10
        
        ncf = NeuralCollaborativeFiltering()
        ncf.fit(implicit_ratings, 
                epochs=epochs, 
                batch_size=batch_size, 
                lr=0.001, 
                weight_decay=1e-5,  # Embedding Regularization
                dropout_rate=0.2,   # Dropout Regularization
                neg_ratio=4)        # 1:4 Negative Sampling
        
        xgb = XGBoostRanker()
        print("XGBoost Ranker initialized for precise reranking.")

    print("\n--- Evaluating Enterprise Multi-Stage Platform ---")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(implicit_ratings[['userId', 'movieId', 'interaction_score']].assign(interaction_score=implicit_ratings['interaction_score']*5.0), reader)
    from src.recommenders.evaluator import Evaluator
    evaluator = Evaluator(cf_recommender.algo, data)
    metrics = evaluator.evaluate()
    
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CineMatch Enterprise CLI")
    parser.add_argument('--train', action='store_true', help='Run training pipeline')
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning for SVD')
    parser.add_argument('--dl', action='store_true', help='Train Deep Learning models (NCF, XGBoost)')
    parser.add_argument('--dataset', type=str, default='small', help='Dataset size: small, 1m, 20m')
    args = parser.parse_args()
    
    if args.train:
        train_pipeline(tune_hyperparams=args.tune, use_dl=args.dl, dataset_size=args.dataset)
    else:
        print("Use --train to run the training pipeline. To start the app, run `streamlit run src/app/streamlit_app.py`")
