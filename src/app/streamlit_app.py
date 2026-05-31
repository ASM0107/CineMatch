import streamlit as st
import pandas as pd
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
from src.recommenders.hybrid import HybridRecommender

st.set_page_config(page_title="CineMatch PRO - AI Movie Recommender", page_icon="🍿", layout="wide")

# Modern Dark Mode CSS
st.markdown("""
    <style>
    .main { background-color: #121212; color: #ffffff; }
    .stButton>button { background-color: #E50914; color: white; border: none; border-radius: 8px; padding: 10px 24px; font-weight: bold; }
    .stButton>button:hover { background-color: #f40612; transform: scale(1.05); }
    .movie-card {
        background-color: #1E1E1E; padding: 20px; border-radius: 12px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.5); margin-bottom: 20px;
        border: 1px solid #333; transition: all 0.3s;
    }
    .movie-card:hover { transform: translateY(-5px); border-color: #E50914; box-shadow: 0 8px 15px rgba(229, 9, 20, 0.3); }
    .movie-title { font-size: 1.3rem; font-weight: 800; color: #fff; margin-bottom: 5px; }
    .movie-genres { color: #aaa; font-size: 0.85rem; margin-bottom: 10px; }
    .movie-score { color: #00E676; font-weight: 700; font-size: 0.9rem; }
    .movie-expl { color: #FFB300; font-size: 0.8rem; font-style: italic; margin-top: 10px; border-top: 1px solid #333; padding-top: 5px;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_prep_data():
    loader = DataLoader()
    movies, ratings, tags = loader.load_data()
    cleaner = DataCleaner()
    clean_ratings = cleaner.clean_ratings(ratings)
    clean_movies = cleaner.clean_movies(movies, tags)
    
    pop_path = 'models/popularity.csv'
    if os.path.exists(pop_path):
        pop_stats = pd.read_csv(pop_path)
    else:
        pop_stats = cleaner.compute_popularity(clean_ratings)
    return clean_movies, clean_ratings, pop_stats

@st.cache_resource
def load_models(_movies, _pop_stats):
    cb = ContentBasedRecommender()
    cb.load_model(_movies)
    cf = CollaborativeRecommender()
    cf.load_model()
    hybrid = HybridRecommender(cb, cf, _pop_stats)
    return cb, cf, hybrid

def display_movie_cards(recommendations_df, score_column=None, show_expl=False):
    if recommendations_df.empty:
        st.warning("No recommendations found.")
        return
        
    cols = st.columns(5)
    for idx, row in enumerate(recommendations_df.itertuples()):
        with cols[idx % 5]:
            score_text = ""
            if score_column:
                score_val = getattr(row, score_column)
                if score_column in ['hybrid_score', 'similarity_score', 'popularity_score']:
                    score_text = f"Confidence: {int(score_val * 100)}%"
                else:
                    score_text = f"Pred Rating: {score_val:.1f} ★"
            
            expl_text = ""
            if show_expl and hasattr(row, 'explanation'):
                expl_text = f"<div class='movie-expl'>💡 {row.explanation}</div>"
                
            st.markdown(f"""
            <div class="movie-card">
                <div class="movie-title">{row.title}</div>
                <div class="movie-genres">{row.genres}</div>
                <div class="movie-score">{score_text}</div>
                {expl_text}
            </div>
            """, unsafe_allow_html=True)

def main():
    st.title("🍿 CineMatch PRO")
    st.markdown("### Next-Gen AI Recommendation System")
    
    try:
        movies, ratings, pop_stats = load_and_prep_data()
        cb, cf, hybrid = load_models(movies, pop_stats)
    except Exception as e:
        st.error(f"Models not trained yet. Run `python main.py --train` first. Error: {e}")
        return

    st.sidebar.header("🎛 Control Panel")
    rec_type = st.sidebar.radio(
        "Explore Categories:",
        ("🏆 Hybrid (Best For You)", "📈 Top Trending", "🎭 Content Similar", "✨ Pure Collaborative")
    )
    
    all_users = sorted(ratings['userId'].unique())
    selected_user = st.sidebar.selectbox("👤 Select User:", all_users, index=0)
    
    st.sidebar.markdown("---")

    if rec_type == "📈 Top Trending":
        st.subheader("🔥 Global Popularity & Trends")
        trending = pop_stats.sort_values(by='popularity_score', ascending=False).head(15)
        trending = pd.merge(trending, movies, on='movieId', how='left')
        display_movie_cards(trending, score_column='popularity_score')

    elif rec_type == "🎭 Content Similar":
        st.subheader("🍿 Find Similar Vibes")
        selected_movie = st.selectbox("Search a movie:", movies['title'].unique())
        if st.button("Generate Matrix"):
            recs = cb.recommend(selected_movie, top_n=10)
            display_movie_cards(recs, score_column='similarity_score')

    elif rec_type == "✨ Pure Collaborative":
        st.subheader(f"✨ SVD Predictions for User {selected_user}")
        if st.button("Predict"):
            recs = cf.recommend(selected_user, movies, ratings, top_n=10)
            display_movie_cards(recs, score_column='predicted_rating')

    elif rec_type == "🏆 Hybrid (Best For You)":
        st.subheader("🔮 Hybrid Smart Engine (Configurable)")
        selected_movie = st.selectbox("A movie you recently enjoyed:", movies['title'].unique())
        
        with st.expander("⚙️ Adjust Recommendation Weights"):
            w_collab = st.slider("User Taste (Collaborative)", 0.0, 1.0, 0.6)
            w_content = st.slider("Similarity (Content)", 0.0, 1.0, 0.25)
            w_pop = st.slider("Popularity Boost", 0.0, 1.0, 0.15)
            
        if st.button("Discover Your Next Favorite"):
            recs = hybrid.recommend(
                user_id=selected_user,
                title=selected_movie,
                movies_df=movies,
                ratings_df=ratings,
                weights=(w_collab, w_content, w_pop),
                top_n=10
            )
            display_movie_cards(recs, score_column='hybrid_score', show_expl=True)

if __name__ == "__main__":
    main()
