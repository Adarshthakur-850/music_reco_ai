from fastapi import FastAPI, HTTPException
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.recommender import MusicRecommender

app = FastAPI(title="Music Recommendation API")
recommender = MusicRecommender()

@app.on_event("startup")
def load_data():
    recommender.load_data()

@app.get("/recommend")
async def recommend_songs(song: str, limit: int = 5):
    try:
        recommendations = recommender.recommend(song, limit)
        if not recommendations:
            raise HTTPException(status_code=404, detail="Song not found or no recommendations available.")
        return {"song": song, "recommendations": recommendations}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/songs")
async def list_songs():
    return {"songs": recommender.get_song_list()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
