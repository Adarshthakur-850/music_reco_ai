import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.recommender import MusicRecommender

def test_recommender():
    print("Testing Music Recommender...")
    try:
        reco = MusicRecommender()
        reco.load_data()
        
        songs = reco.get_song_list()
        if not songs:
            raise ValueError("No songs loaded.")
            
        test_song = songs[0]
        recommendations = reco.recommend(test_song)
        
        print(f"Recommendations for '{test_song}':")
        for r in recommendations:
            print(f"- {r['song_name']} ({r['genre']})")
            
        assert len(recommendations) > 0
        print("Recommender test passed!")
        
    except Exception as e:
        print(f"Test failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_recommender()
