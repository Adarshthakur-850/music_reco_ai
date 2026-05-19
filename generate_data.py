import pandas as pd
import numpy as np
import os

def generate_songs_data(n_samples=50):
    np.random.seed(42)
    
    genres = ['Pop', 'Rock', 'Jazz', 'Classical', 'Hip-Hop']
    artists = [f"Artist_{i}" for i in range(1, 21)]
    
    data = []
    
    for i in range(n_samples):
        genre = np.random.choice(genres)
        
        # Simulate features based on genre to make recommendation meaningful
        if genre == 'Pop':
            tempo = np.random.normal(120, 10)
            mfcc_mean = np.random.normal(0, 1, 20) + 5
        elif genre == 'Rock':
            tempo = np.random.normal(130, 15)
            mfcc_mean = np.random.normal(0, 1, 20) + 2
        elif genre == 'Jazz':
            tempo = np.random.normal(100, 20)
            mfcc_mean = np.random.normal(0, 1, 20) - 2
        elif genre == 'Classical':
            tempo = np.random.normal(80, 15)
            mfcc_mean = np.random.normal(0, 1, 20) - 5
        elif genre == 'Hip-Hop':
            tempo = np.random.normal(95, 10)
            mfcc_mean = np.random.normal(0, 1, 20) + 3
            
        # Create a feature vector string (space separated) for storage
        features = list(mfcc_mean) + [tempo]
        features_str = ",".join(map(str, features))
        
        data.append({
            'song_id': i,
            'song_name': f"Song_{i}",
            'artist': np.random.choice(artists),
            'genre': genre,
            'features': features_str,
            'filepath': f"data/audio/song_{i}.mp3" # Placeholder
        })
    
    df = pd.DataFrame(data)
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'songs.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dummy data generated at {output_path}")

if __name__ == "__main__":
    generate_songs_data()
