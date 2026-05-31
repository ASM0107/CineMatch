import streamlit as st
import pandas as pd
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
from src.recommenders.hybrid import HybridRecommender

st.set_page_config(page_title="CineMatch - AI Movie Recommender", page_icon="🎬", layout="wide")

# Custom CSS for modern UI
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #fafafa;
    }
    .stButton>button {
        background-color: #e50914;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px 24px;
        transition: all 0.3s ease 0s;
    }
    .stButton>button:hover {
        background-color: #f40612;
        transform: translateY(-2px);
    }
    .movie-card {
        background-color: #1f2937;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        margin-bottom: 1rem;
        border: 1px solid #374151;
        transition: transform 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-5px);
        border-color: #e50914;
    }
    .movie-title {
        font-size: 1.2rem;
        font-weight: bold;
        color: #fff;
        margin-bottom: 0.5rem;
    }
    .movie-genres {
        color: #9ca3af;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }
    .movie-score {
        color: #fbbf24;
        font-weight: bold;
    }
    h1, h2, h3 {
        color: #e50914 !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_prep_data():
    loader = DataLoader()
    movies, ratings, tags = loader.load_data()
    cleaner = DataCleaner()
    clean_movies = cleaner.clean_movies(movies, tags)
    clean_ratings = cleaner.clean_ratings(ratings)
    return clean_movies, clean_ratings

@st.cache_resource
def load_models(_movies):
    cb = ContentBasedRecommender()
    cb.load_model(_movies)
    
    cf = CollaborativeRecommender()
    cf.load_model()
    
    hybrid = HybridRecommender(cb, cf)
    return cb, cf, hybrid

def display_movie_cards(recommendations_df, score_column=None):
    if recommendations_df.empty:
        st.warning("No recommendations found.")
        return
        
    cols = st.columns(5)
    for idx, row in enumerate(recommendations_df.itertuples()):
        with cols[idx % 5]:
            score_text = ""
            if score_column:
                score_val = getattr(row, score_column)
                score_text = f"Score: {score_val:.2f}"
                
            st.markdown(f"""
            <div class="movie-card">
                <div class="movie-title">{row.title}</div>
                <div class="movie-genres">{row.genres}</div>
                <div class="movie-score">{score_text}</div>
            </div>
            """, unsafe_allow_html=True)

def main():
    st.title("🎬 CineMatch")
    st.markdown("### Your AI-Powered Movie Recommendation Engine")
    
    with st.spinner("Loading AI Models and Data..."):
        try:
            movies, ratings = load_and_prep_data()
            cb, cf, hybrid = load_models(movies)
        except Exception as e:
            st.error(f"Error loading models. Please run `python main.py --train` first. Details: {e}")
            return

    st.sidebar.header("🔍 Options")
    rec_type = st.sidebar.radio(
        "Choose Recommendation Type:",
        ("Hybrid (Personalized + Similar)", "Content-Based (Similar Movies)", "Collaborative (For You)", "Top Trending")
    )
    
    # Simulate User Login
    all_users = sorted(ratings['userId'].unique())
    selected_user = st.sidebar.selectbox("👤 Simulate User Login:", all_users, index=0)
    
    st.sidebar.markdown("---")
    st.sidebar.info("CineMatch uses Machine Learning to find the perfect movie for your night.")

    if rec_type == "Top Trending":
        st.subheader("🔥 Top Trending Movies")
        # Simple popularity metric: most rated and high average rating
        popular_movies = ratings.groupby('movieId').agg(
            rating_count=('rating', 'count'),
            rating_mean=('rating', 'mean')
        ).reset_index()
        # Filter movies with at least 50 ratings
        popular_movies = popular_movies[popular_movies['rating_count'] > 50]
        # Calculate a bayesian average or simple sort
        popular_movies = popular_movies.sort_values(by='rating_mean', ascending=False).head(10)
        trending = pd.merge(popular_movies, movies, on='movieId', how='left')
        display_movie_cards(trending, score_column='rating_mean')

    elif rec_type == "Content-Based (Similar Movies)":
        st.subheader("🍿 Find Similar Movies")
        selected_movie = st.selectbox("Type or select a movie you like:", movies['title'].unique())
        
        if st.button("Get Recommendations"):
            with st.spinner(f"Finding movies similar to '{selected_movie}'..."):
                recs = cb.recommend(selected_movie, top_n=10)
                display_movie_cards(recs, score_column='similarity_score')

    elif rec_type == "Collaborative (For You)":
        st.subheader(f"✨ Personalized Picks for User #{selected_user}")
        
        user_history = ratings[ratings['userId'] == selected_user]
        user_history_merged = pd.merge(user_history, movies, on='movieId').sort_values(by='rating', ascending=False)
        
        with st.expander("View your highly rated movies"):
            st.dataframe(user_history_merged[['title', 'genres', 'rating']].head(10))
            
        if st.button("Generate My Picks"):
            with st.spinner("Crunching the numbers with SVD..."):
                recs = cf.recommend(selected_user, movies, ratings, top_n=10)
                display_movie_cards(recs, score_column='predicted_rating')

    elif rec_type == "Hybrid (Personalized + Similar)":
        st.subheader("🔮 Hybrid Smart Recommendations")
        st.markdown("Combines **what you watch** (Collaborative) with **movie features** (Content-Based)!")
        
        selected_movie = st.selectbox("Pick a movie you recently enjoyed:", movies['title'].unique())
        
        col1, col2 = st.columns(2)
        content_weight = col1.slider("Content Weight (Similarity)", 0.0, 1.0, 0.5)
        collab_weight = col2.slider("Collaborative Weight (User Taste)", 0.0, 1.0, 0.5)
        
        if st.button("Discover Magic"):
            with st.spinner("Blending Content-Based and Collaborative Filtering..."):
                recs = hybrid.recommend(
                    user_id=selected_user,
                    title=selected_movie,
                    movies_df=movies,
                    ratings_df=ratings,
                    content_weight=content_weight,
                    collab_weight=collab_weight,
                    top_n=10
                )
                display_movie_cards(recs, score_column='hybrid_score')

if __name__ == "__main__":
    main()
