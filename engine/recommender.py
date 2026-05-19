import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import os

class MusicRecommender:
    def __init__(self, data_path=None):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'songs.csv')
        self.data_path = data_path
        self.df = None
        self.similarity_matrix = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        
        # Parse features string back to numpy array
        # Assuming features are stored as "v1,v2,v3..."
        feature_matrix = np.array([list(map(float, x.split(','))) for x in self.df['features']])
        
        # Normalize features
        normalized_features = self.scaler.fit_transform(feature_matrix)
        
        # Compute Cosine Similarity
        self.similarity_matrix = cosine_similarity(normalized_features)
        
    def recommend(self, song_name, n_recommendations=5):
        if self.df is None:
            self.load_data()
            
        # Find index of the song
        try:
            idx = self.df[self.df['song_name'] == song_name].index[0]
        except IndexError:
            return [] # Song not found
            
        # Get similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        
        # Sort by similarity (descending)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N (excluding the song itself at index 0)
        top_indices = [i[0] for i in sim_scores[1:n_recommendations+1]]
        
        recommendations = self.df.iloc[top_indices][['song_name', 'artist', 'genre']].to_dict('records')
        return recommendations

    def get_song_list(self):
        if self.df is None:
            self.load_data()
        return self.df['song_name'].tolist()

if __name__ == "__main__":
    recommender = MusicRecommender()
    recommender.load_data()
    print("Songs available:", recommender.get_song_list()[:5])
    
    test_song = recommender.get_song_list()[0]
    print(f"Recommendations for {test_song}:")
    print(recommender.recommend(test_song))
