from surprise import Reader, Dataset, SVD
from surprise.model_selection import GridSearchCV
import joblib
import os
import pandas as pd

class CollaborativeRecommender:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.algo = None

    def fit(self, ratings_df, perform_tuning=False):
        print("Training Collaborative Recommender (SVD)...")
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)
        
        if perform_tuning:
            print("Running Hyperparameter Tuning (GridSearchCV)...")
            param_grid = {
                "n_factors": [50, 100, 150],
                "lr_all": [0.002, 0.005, 0.01],
                "reg_all": [0.02, 0.05, 0.1],
                "n_epochs": [20, 30]
            }
            gs = GridSearchCV(SVD, param_grid, measures=['rmse', 'mae'], cv=3, n_jobs=-1)
            gs.fit(data)
            
            print(f"Best RMSE: {gs.best_score['rmse']:.4f}")
            print(f"Best Params (RMSE): {gs.best_params['rmse']}")
            self.algo = gs.best_estimator['rmse']
        else:
            # Default good params if skipping tuning
            self.algo = SVD(n_factors=100, n_epochs=30, lr_all=0.005, reg_all=0.05)
            
        trainset = data.build_full_trainset()
        self.algo.fit(trainset)
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        joblib.dump(self.algo, os.path.join(self.model_dir, 'svd_model.pkl'))
        print("Collaborative Recommender trained.")

    def load_model(self):
        model_path = os.path.join(self.model_dir, 'svd_model.pkl')
        if os.path.exists(model_path):
            self.algo = joblib.load(model_path)
        else:
            raise FileNotFoundError("SVD model not found. Please train first.")

    def predict_rating(self, user_id, movie_id):
        return self.algo.predict(user_id, movie_id).est

    def recommend(self, user_id, movies_df, ratings_df, top_n=10):
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_movie_ids = user_ratings['movieId'].tolist()
        
        all_movies = movies_df['movieId'].tolist()
        unseen_movies = [m for m in all_movies if m not in watched_movie_ids]
        
        predictions = []
        for movie_id in unseen_movies:
            est_rating = self.predict_rating(user_id, movie_id)
            predictions.append((movie_id, est_rating))
            
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_predictions = predictions[:top_n]
        
        rec_df = pd.DataFrame(top_predictions, columns=['movieId', 'predicted_rating'])
        return pd.merge(rec_df, movies_df, on='movieId', how='left')
