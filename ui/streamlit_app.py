import streamlit as st
import requests
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.recommender import MusicRecommender

st.set_page_config(page_title="Music Recommender")

st.title("Music Recommendation System")
st.markdown("Select a song to get recommendations based on audio features.")

# Initialize recommender directly for simpler Streamlit deployment (can also use API)
@st.cache_resource
def get_recommender():
    reco = MusicRecommender()
    reco.load_data()
    return reco

try:
    recommender = get_recommender()
    song_list = recommender.get_song_list()
    
    selected_song = st.selectbox("Select a Song", song_list)
    
    if st.button("Recommend"):
        recommendations = recommender.recommend(selected_song)
        
        st.subheader(f"Songs similar to '{selected_song}':")
        
        if recommendations:
            for i, song in enumerate(recommendations, 1):
                st.markdown(f"**{i}. {song['song_name']}** by {song['artist']} ({song['genre']})")
        else:
            st.warning("No recommendations found.")
            
except Exception as e:
    st.error(f"Error initializing system: {e}")
