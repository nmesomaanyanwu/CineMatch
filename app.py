from flask import Flask, render_template, request, jsonify, session
from models.recommender import MovieRecommender
import os
import json
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev_secret_key_change_in_production')

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

recommender = MovieRecommender()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat')
def chat():
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
def chat_api():
    try:
        data = request.json
        user_message = data.get('message', '')
        conversation_history = data.get('history', [])
        
        messages = [
            {
                "role": "system",
                "content": """You are a friendly movie recommendation assistant. Your job is to understand the user's mood and preferences, then recommend movies from the available database.

Ask engaging questions about:
- Their current mood or feeling
- What kind of story they want to experience
- Their preferred genres
- Whether they want something familiar or new

Based on their responses, identify their mood and recommend appropriate movies. Be conversational and enthusiastic about movies!

When recommending movies, respond in JSON format with this structure:
{
    "message": "your conversational response",
    "mood": "identified mood (happy/sad/excited/relaxed/scared/motivated/thoughtful/romantic/adventurous/nostalgic)",
    "recommend": true/false
}

Only set recommend to true when you have enough information to make good recommendations."""
            }
        ]
        
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_message})
        
        response = openai_client.chat.completions.create(
            model="gpt-5",
            messages=messages,
            response_format={"type": "json_object"}
        )
        
        ai_response = json.loads(response.choices[0].message.content)
        
        result = {
            "message": ai_response.get("message", "I'd love to help you find the perfect movie!"),
            "mood": ai_response.get("mood", None),
            "recommend": ai_response.get("recommend", False)
        }
        
        if result['recommend'] and result['mood']:
            recommendations = recommender.get_recommendations_by_mood(result['mood'], n=12)
            result['recommendations'] = recommendations
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e), "message": "Sorry, I'm having trouble right now. Please try again!"}), 500

@app.route('/api/recommendations/top')
def get_top_recommendations():
    try:
        n = request.args.get('n', 20, type=int)
        movies = recommender.get_top_rated_movies(n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommendations/genre')
def get_genre_recommendations():
    try:
        genres = request.args.get('genres', '').split(',')
        genres = [g.strip() for g in genres if g.strip()]
        n = request.args.get('n', 20, type=int)
        min_rating = request.args.get('min_rating', 7.0, type=float)
        
        movies = recommender.get_recommendations_by_genres(genres, n, min_rating)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommendations/mood')
def get_mood_recommendations():
    try:
        mood = request.args.get('mood', 'happy')
        n = request.args.get('n', 15, type=int)
        
        movies = recommender.get_recommendations_by_mood(mood, n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommendations/similar/<int:movie_id>')
def get_similar_movies(movie_id):
    try:
        n = request.args.get('n', 10, type=int)
        movies = recommender.get_content_based_recommendations(movie_id, n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/movie/<int:movie_id>')
def get_movie(movie_id):
    try:
        movie = recommender.get_movie_by_id(movie_id)
        if movie:
            return jsonify(movie)
        else:
            return jsonify({"error": "Movie not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/search')
def search_movies():
    try:
        query = request.args.get('q', '')
        n = request.args.get('n', 20, type=int)
        
        if not query:
            return jsonify([])
        
        movies = recommender.search_movies(query, n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/random')
def get_random():
    try:
        n = request.args.get('n', 10, type=int)
        movies = recommender.get_random_movies(n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommendations/collaborative/<int:user_id>')
def get_collaborative_recommendations_api(user_id):
    try:
        n = request.args.get('n', 10, type=int)
        movies = recommender.get_collaborative_recommendations(user_id, n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/recommendations/hybrid/<int:user_id>')
def get_hybrid_recommendations_api(user_id):
    try:
        n = request.args.get('n', 20, type=int)
        movies = recommender.get_hybrid_recommendations(user_id, n)
        return jsonify(movies)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, debug=True)
