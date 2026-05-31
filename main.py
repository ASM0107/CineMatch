import argparse
from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
from surprise import Reader, Dataset

def train_pipeline():
    print("Starting ML Pipeline for CineMatch...")
    
    loader = DataLoader()
    movies, ratings, tags = loader.load_data()
    
    cleaner = DataCleaner()
    clean_movies = cleaner.clean_movies(movies, tags)
    clean_ratings = cleaner.clean_ratings(ratings)
    
    cb_recommender = ContentBasedRecommender()
    cb_recommender.fit(clean_movies)
    
    cf_recommender = CollaborativeRecommender()
    cf_recommender.fit(clean_ratings)
    
    # Evaluate SVD
    print("Evaluating Collaborative Filtering (SVD)...")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(clean_ratings[['userId', 'movieId', 'rating']], reader)
    from src.recommenders.evaluator import Evaluator
    evaluator = Evaluator(cf_recommender.algo, data)
    metrics = evaluator.evaluate()
    
    print("Pipeline completed successfully.")
    print(f"Metrics: {metrics}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CineMatch CLI")
    parser.add_argument('--train', action='store_true', help='Run training pipeline')
    args = parser.parse_args()
    
    if args.train:
        train_pipeline()
    else:
        print("Use --train to run the training pipeline. To start the app, run `streamlit run src/app/streamlit_app.py`")
