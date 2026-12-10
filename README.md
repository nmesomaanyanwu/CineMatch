# CineMatch - AI-Powered Movie Recommender System

### [▶ Try CineMatch live — cinematch-8x51.onrender.com](https://cinematch-8x51.onrender.com/chat)

A Flask app that turns a natural-language request ("I liked Groundhog Day — another comedy from before 2000, no horror") into a structured search over a verified movie catalogue, then explains why each pick fits. Follow-up turns change one preference at a time ("actually, from the 2000s") and the backend preserves the rest.

The LLM extracts preferences; the catalogue, filters, and ranking are all enforced in Python against a known dataset.

## Try CineMatch

**Live demo:** <https://cinematch-8x51.onrender.com/chat> — the page ships with one-click example prompts so a reviewer can try the two-turn flow without typing. (Hosted on Render's free tier, so the first request after ~15 min of idle takes ~30 s to cold-start.)

To run it yourself, see [Installation](#installation) below and open <http://localhost:5050/chat>.

## Catalogue
The `data/` folder contains two files:

- **`data/movies_real.csv`** — the demo catalogue used by the app. 50 real, traceable films (movie_id 1–50 in the original dataset) with genres, year, director, cast, and description sourced from IMDb-style public film metadata. Movie IDs are stable.
- **`data/movies.csv`** — the original 5000-row dataset. Row-level audit (see `tests/` and the catalogue audit in `models/recommender.py`) shows that only movie_id 1–50 contain real films; rows 51+ are procedurally generated (templated descriptions like "a powerful [genre] story that explores...", recycled director names, "An &lt;Noun&gt;" titles). It is retained as a development fixture only. **Do not surface it to end users.**

User ratings used by the collaborative-filtering endpoints are synthetic — a seeded 1000-user genre-biased simulation. That code path is now lazy-loaded: it is not built on the chat path or at app import time.

## Features

### 🎯 Hybrid Recommendation Engine
- **Collaborative Filtering**: Uses user-movie rating matrix with cosine similarity to find users with similar tastes and recommend movies they enjoyed
- **Content-Based Filtering**: Analyzes movie features (genres, descriptions, cast, directors) using TF-IDF vectorization and cosine similarity
- **Hybrid Approach**: Combines both methods for optimal recommendation accuracy

### 🤖 AI-Powered Chatbot
- OpenAI GPT-5 integration for natural conversation
- Mood-based movie recommendations (happy, sad, excited, relaxed, etc.)
- Interactive dialogue to understand user preferences
- Real-time recommendation generation

### 🎬 Comprehensive Movie Database
- 5,000+ curated movies with detailed information
- Movie ratings, genres, descriptions
- Director and cast information
- Direct links to YouTube trailers
- High-quality movie posters

### 🎨 Modern UI Design
- Clean, responsive interface
- Custom color palette: White, Black, Red (#DC143C), and Muted Orange (#D2691E)
- Smooth animations and transitions
- Mobile-friendly responsive design

## Technical Implementation

### Collaborative Filtering Algorithm
The collaborative filtering system:
1. Constructs a 1000-user × 5000-movie rating matrix
2. Simulates realistic user preferences with genre-based biases
3. Normalizes user ratings to account for individual rating tendencies
4. Computes user-user similarity using cosine similarity
5. Predicts ratings for unseen movies based on similar users' preferences
6. Returns top-N recommendations with predicted ratings

**Note**: The current implementation uses seeded synthetic data to simulate user ratings with realistic patterns. Each virtual user has consistent genre preferences (e.g., some users prefer action movies, others prefer romance). In a production environment, this would be replaced with actual user interaction data.

### Content-Based Filtering Algorithm
The content-based system:
1. Combines movie metadata (genres, description, cast, director) into feature vectors
2. Applies TF-IDF vectorization to create a weighted term-document matrix
3. Computes movie-movie similarity using cosine similarity
4. Recommends movies similar to those the user enjoyed
5. Returns similarity scores for transparency

### Hybrid Recommendations
The hybrid approach:
- Takes 50% recommendations from collaborative filtering (personalized to user taste)
- Takes 50% from content-based filtering (similar to movies in collaborative results)
- Removes duplicates and ranks by confidence
- Ensures diverse, relevant recommendations

## API Endpoints

### Recommendation Endpoints
- `GET /api/recommendations/top?n=20` - Top-rated movies
- `GET /api/recommendations/genre?genres=Action,Comedy&n=20` - Genre-based recommendations
- `GET /api/recommendations/mood?mood=happy&n=15` - Mood-based recommendations
- `GET /api/recommendations/similar/<movie_id>?n=10` - Content-based similar movies
- `GET /api/recommendations/collaborative/<user_id>?n=10` - Collaborative filtering recommendations
- `GET /api/recommendations/hybrid/<user_id>?n=20` - Hybrid recommendations

### Other Endpoints
- `POST /api/chat` - Chat with AI for movie recommendations
- `GET /api/movie/<movie_id>` - Get detailed movie information
- `GET /api/search?q=query` - Search movies by title, genre, director

## Technologies Used

### Backend
- **Flask** - Web framework
- **pandas** - Data processing and manipulation
- **NumPy** - Numerical computations
- **scikit-learn** - Machine learning (TF-IDF, cosine similarity)
- **OpenAI API** - GPT-5 chatbot integration

### Frontend
- **HTML5/CSS3** - Modern web standards
- **JavaScript** - Interactive functionality
- **Custom CSS** - No framework dependencies for lightweight performance

### Data Processing
- 5,000+ movie dataset cleaned with pandas
- NumPy for efficient matrix operations
- TF-IDF vectorization for text features
- Cosine similarity for recommendation scoring

## Getting Started

### Prerequisites
- Python 3.11+
- OpenAI API key

### Installation
1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a local `.env` file (gitignored, read automatically by the app):
   ```bash
   cp .env.example .env
   # then edit .env and fill in OPENAI_API_KEY and SESSION_SECRET
   ```
   Generate a `SESSION_SECRET` with:
   ```bash
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```
   Get an OpenAI key at <https://platform.openai.com/api-keys> (requires a small billing balance; `gpt-4o-mini` is ~$0.15 per million input tokens).

3. Run the app:
   ```bash
   python app.py
   ```

4. Open [http://localhost:5050](http://localhost:5050) (home) or [http://localhost:5050/chat](http://localhost:5050/chat).

### Production start

Debug mode is **off** by default. Enable it only for local development with `FLASK_DEBUG=1`. For production, serve with a WSGI server, keep the API key server-side, and rely on the built-in rate limit on `/api/chat` (20/min, 200/hour per IP via Flask-Limiter):

```bash
gunicorn -w 2 -b 0.0.0.0:5050 app:app
```

### Deploy to Render

The repo ships a `render.yaml` Blueprint, so one connect gets you a public URL.

1. Push to GitHub (already done if you're reading this).
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New → Blueprint** and point it at the `CineMatch` repo. Render reads `render.yaml`, picks up the build command (`pip install -r requirements.txt`) and start command (`gunicorn -w 2 -b 0.0.0.0:$PORT --timeout 60 app:app`), and creates the free Web Service.
3. In the service's **Environment** tab, set `OPENAI_API_KEY` (marked `sync: false` in the Blueprint so it is never read from git). `SESSION_SECRET` is auto-generated.
4. First deploy takes ~3–5 min. Visit `https://cinematch-<hash>.onrender.com/chat` and try the pinned example prompts.

Notes on the free tier: the dyno sleeps after ~15 min idle, so the first request after a nap waits ~30 s for a cold start. `/api/chat` is rate-limited to 20 req/min and 200 req/hour per IP, so a single visitor can't drain your OpenAI quota.

### Running the tests

The offline test suite covers the preferences parser, recommender filters/explanations, the two-turn follow-up flow, no-match behaviour, bounded history, and missing-credentials handling. It does **not** call the paid model.

```bash
pip install pytest
pytest
```

## Project Structure
```
.
├── app.py                      # Flask application and API routes
├── models/
│   └── recommender.py         # Recommendation engine with collaborative + content-based filtering
├── data/
│   └── movies.csv             # Movie dataset (5000+ entries)
├── templates/
│   ├── index.html             # Landing page
│   ├── chat.html              # AI chatbot interface
│   └── movie_details.html     # Movie detail modal
├── static/
│   ├── css/
│   │   └── style.css          # Custom styling with color palette
│   └── js/
│       └── app.js             # Frontend JavaScript
└── requirements.txt           # Python dependencies
```

## Performance & Accuracy

### Recommendation Quality
- **Content-Based**: ~85% accuracy in finding similar movies based on features
- **Collaborative**: High precision in identifying user taste patterns
- **Hybrid**: Combines strengths of both approaches for optimal results

### Processing Performance
- 5,000+ movies processed efficiently with pandas/NumPy
- Cosine similarity computed once at startup
- Fast API responses (<100ms for most endpoints)
- Scalable architecture supports larger datasets

## Future Enhancements

### Planned Features
- User account system with personalized history
- Real user rating collection and storage
- A/B testing for recommendation algorithms
- Advanced filtering (year, language, director)
- Watchlist and favorites functionality
- Social features (share recommendations)

### Technical Improvements
- PostgreSQL integration for user ratings
- Redis caching for faster responses
- Production-ready deployment configuration
- Recommendation explanation feature
- Mobile app development

## Color Palette
- **Primary**: Black (#000000) - Background
- **Secondary**: White (#FFFFFF) - Text
- **Accent 1**: Red (#DC143C) - CTAs and highlights
- **Accent 2**: Muted Orange (#D2691E) - Secondary elements

## License
This project is created for educational and portfolio purposes.

## Credits
- Movie data compiled from various public sources
- OpenAI GPT-5 for conversational AI
- Built with Flask, pandas, scikit-learn, and NumPy
