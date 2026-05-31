from .retrieval import CandidateRetrieval
from .ranking import ModelRanker
from .reranking import DiversityReranker
from .explainability import Explainer
import pandas as pd

class MultiStagePipeline:
    def __init__(self, content_model, collab_model, pop_stats):
        """
        Initializes the entire multi-stage recommendation architecture.
        Inspired by modern large-scale recommender systems (Netflix, YouTube).
        """
        self.retriever = CandidateRetrieval(content_model, pop_stats)
        self.ranker = ModelRanker(collab_model, pop_stats)
        self.reranker = DiversityReranker()
        self.explainer = Explainer()

    def run(self, user_id, context_title, movies_df, ratings_df, top_n=10):
        """
        Executes the 4-stage pipeline.
        """
        # Get user's watch history
        user_ratings = ratings_df[ratings_df['userId'] == user_id]
        watched_ids = user_ratings['movieId'].tolist()

        # STAGE 1: Retrieval (Candidate Generation)
        candidates = self.retriever.retrieve(context_title, num_candidates=200)

        # STAGE 2: Ranking
        ranked_df = self.ranker.rank(user_id, candidates, movies_df)

        # STAGE 3: Reranking (Diversity & watched-filtering)
        reranked_df = self.reranker.rerank(ranked_df, watched_ids, top_n=top_n)

        # STAGE 4: Explainability
        final_df = self.explainer.generate_explanations(reranked_df, context_title)

        return final_df
