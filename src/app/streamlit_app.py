import streamlit as st
import pandas as pd
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.data_loader import DataLoader
from src.preprocessing.cleaner import DataCleaner
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender
from src.recommenders.multistage_pipeline import MultiStagePipeline

st.set_page_config(page_title="CineMatch PLATFORM - AI Movie Recommender", page_icon="🍿", layout="wide")

# Modern Dark Mode CSS
st.markdown("""
    <style>
    .main { background-color: #0d1117; color: #e6edf3; }
    .stButton>button { background-color: #238636; color: white; border: none; border-radius: 6px; padding: 10px 24px; font-weight: bold; }
    .stButton>button:hover { background-color: #2ea043; transform: scale(1.02); }
    .movie-card {
        background-color: #161b22; padding: 20px; border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.4); margin-bottom: 20px;
        border: 1px solid #30363d; transition: all 0.2s;
    }
    .movie-card:hover { transform: translateY(-3px); border-color: #58a6ff; }
    .movie-title { font-size: 1.2rem; font-weight: 800; color: #e6edf3; margin-bottom: 5px; }
    .movie-genres { color: #8b949e; font-size: 0.85rem; margin-bottom: 10px; }
    .movie-score { color: #58a6ff; font-weight: 700; font-size: 0.9rem; }
    .movie-expl { color: #f2cc60; font-size: 0.8rem; font-style: italic; margin-top: 10px; border-top: 1px solid #30363d; padding-top: 5px;}
    .stage-badge { background-color: #1f6feb; padding: 3px 8px; border-radius: 12px; font-size: 0.75rem; color: white; font-weight: bold;}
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
    
    # Initialize the Multi-Stage Orchestrator
    pipeline = MultiStagePipeline(cb, cf, _pop_stats)
    return pipeline

def display_movie_cards(recommendations_df, score_column=None, show_expl=False):
    if recommendations_df.empty:
        st.warning("No recommendations found.")
        return
        
    cols = st.columns(5)
    for idx, row in enumerate(recommendations_df.itertuples()):
        with cols[idx % 5]:
            score_text = ""
            if score_column and hasattr(row, score_column):
                score_val = getattr(row, score_column)
                if score_column == 'rank_score':
                    score_text = f"Confidence: {int((score_val/5.0) * 100)}%"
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
    st.title("🍿 CineMatch PLATFORM")
    st.markdown("### Large-Scale Multi-Stage Recommendation Architecture")
    
    try:
        movies, ratings, pop_stats = load_and_prep_data()
        pipeline = load_models(movies, pop_stats)
    except Exception as e:
        st.error(f"Models not trained yet. Run `python main.py --train` first. Error: {e}")
        return

    st.sidebar.header("🎛 Control Panel")
    all_users = sorted(ratings['userId'].unique())
    selected_user = st.sidebar.selectbox("👤 Select User Context:", all_users, index=0)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Pipeline Stages:**")
    st.sidebar.markdown("1. <span class='stage-badge'>Retrieval</span> (Candidate Gen)", unsafe_allow_html=True)
    st.sidebar.markdown("2. <span class='stage-badge'>Ranking</span> (Implicit SVD)", unsafe_allow_html=True)
    st.sidebar.markdown("3. <span class='stage-badge'>Reranking</span> (Diversity)", unsafe_allow_html=True)
    st.sidebar.markdown("4. <span class='stage-badge'>Explain</span> (User Trust)", unsafe_allow_html=True)

    st.subheader("🔮 Full Pipeline Discovery")
    st.markdown("The system is running the full multi-stage architecture behind the scenes.")
    
    selected_movie = st.selectbox("Trigger Context (What did you just watch?):", movies['title'].unique())
    
    if st.button("Run Recommendation Pipeline"):
        with st.spinner("Executing Retrieval -> Ranking -> Reranking -> Explainability..."):
            recs = pipeline.run(
                user_id=selected_user,
                context_title=selected_movie,
                movies_df=movies,
                ratings_df=ratings,
                top_n=10
            )
            display_movie_cards(recs, score_column='rank_score', show_expl=True)

if __name__ == "__main__":
    main()
