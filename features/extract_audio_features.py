import librosa
import numpy as np
import os
import pandas as pd

def extract_features(file_path):
    """
    Extract audio features from a file using librosa.
    Returns a combined feature vector.
    """
    try:
        y, sr = librosa.load(file_path, duration=30)
        
        # MFCC (Mean)
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).T, axis=0)
        
        # Chroma (Mean)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
        
        # Spectral Contrast (Mean)
        contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)
        
        # Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # Combine features
        features = np.hstack([mfcc, chroma, contrast, [tempo]])
        return features
        
    except Exception as e:
        print(f"Error extracting features for {file_path}: {e}")
        return None

def process_directory(directory_path, output_csv):
    """
    Process all audio files in a directory and save features to CSV.
    """
    data = []
    for root, _, files in os.walk(directory_path):
        for file in files:
            if file.endswith(('.mp3', '.wav', '.flac')):
                file_path = os.path.join(root, file)
                print(f"Processing {file}...")
                
                features = extract_features(file_path)
                
                if features is not None:
                    features_str = ",".join(map(str, features))
                    data.append({
                        'filename': file,
                        'filepath': file_path,
                        'features': features_str
                    })
    
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"Features saved to {output_csv}")

if __name__ == "__main__":
    # Example usage (commented out as actual audio files are not present)
    # process_directory('data/audio', 'data/extracted_features.csv')
    pass
