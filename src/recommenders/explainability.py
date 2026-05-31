import pandas as pd

class Explainer:
    def __init__(self):
        pass

    def generate_explanations(self, final_df, context_title):
        """
        STAGE 4: EXPLAINABILITY
        Generates human-readable, logical explanations for why an item surfaced.
        Crucial for user trust in modern recommendation platforms.
        """
        if final_df.empty:
            return final_df
            
        explanations = []
        for _, row in final_df.iterrows():
            expl = f"Selected for you."
            
            if row.get('predicted_rating', 0) > 4.2:
                expl = "Highly predicted to match your taste."
            elif row.get('popularity_score', 0) > 0.8:
                expl = "Trending globally right now."
            
            if context_title:
                expl += f" Similar vibe to '{context_title}'."
                
            explanations.append(expl)
            
        final_df['explanation'] = explanations
        return final_df
