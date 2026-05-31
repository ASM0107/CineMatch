import pandas as pd

class DataCleaner:
    def __init__(self):
        pass

    def clean_movies(self, movies_df, tags_df):
        """
        Merge movies with tags to create a rich 'content' feature.
        Extract year from title.
        """
        df = movies_df.copy()
        
        # Extract year
        df['year'] = df['title'].str.extract(r'\((\d{4})\)')
        df['title'] = df['title'].str.replace(r'\(\d{4}\)', '', regex=True).str.strip()
        
        # Replace '|' with spaces in genres
        df['genres'] = df['genres'].str.replace('|', ' ')
        
        if not tags_df.empty:
            # Group tags by movieId
            tags_grouped = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
            df = pd.merge(df, tags_grouped, on='movieId', how='left')
            df['tag'] = df['tag'].fillna('')
        else:
            df['tag'] = ''
            
        # Create combined content feature
        df['content'] = df['genres'] + ' ' + df['tag']
        return df

    def clean_ratings(self, ratings_df):
        """
        Clean ratings dataframe if necessary
        """
        df = ratings_df.copy()
        # Drop timestamp if not needed
        if 'timestamp' in df.columns:
            df = df.drop(columns=['timestamp'])
        return df
