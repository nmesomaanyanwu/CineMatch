# Movie Recommender System

## Overview
A personalized movie recommender system built with Python, Flask, pandas, scikit-learn, and NumPy. Features an AI-powered chatbot using OpenAI API that interacts with users based on their mood and preferences.

## Key Features
- **Hybrid Recommendation Engine**: Combines collaborative and content-based filtering using cosine similarity
- **AI Chatbot**: OpenAI-powered chatbot that asks about user mood and recommends movies
- **Interactive Web Interface**: Flask-based web app with real-time recommendations
- **Movie Details**: Descriptions, ratings, and trailer links for each recommended movie
- **Dataset**: 5000+ movie entries processed with pandas and NumPy

## Color Palette
- White (#FFFFFF)
- Black (#000000)
- Red (#DC143C)
- Muted Orange (#D2691E)

## Project Structure
```
/
├── app.py                 # Main Flask application
├── data/
│   └── movies.csv        # Movie dataset (5000+ entries)
├── models/
│   └── recommender.py    # Recommendation engine
├── templates/
│   ├── index.html        # Landing page
│   ├── chat.html         # Chatbot interface
│   └── movie_details.html # Movie detail view
├── static/
│   ├── css/
│   │   └── style.css     # Main stylesheet
│   └── js/
│       └── app.js        # Frontend JavaScript
└── requirements.txt      # Python dependencies
```

## Technologies
- **Backend**: Flask, Python 3.11
- **Data Processing**: pandas, NumPy
- **ML/Recommendation**: scikit-learn (cosine similarity)
- **AI Chatbot**: OpenAI API
- **Frontend**: HTML5, CSS3, JavaScript

## Recent Changes
- 2025-11-13: Initial project setup with Flask and required dependencies
- 2025-11-13: Created project structure and documentation
- 2025-11-13: Implemented collaborative filtering using user-movie rating matrix and cosine similarity
- 2025-11-13: Added hybrid recommendation system combining collaborative and content-based filtering
- 2025-11-13: Created API endpoints for collaborative, content-based, and hybrid recommendations

## User Preferences
- Color scheme: White, black, red, and muted orange
- Features: Chatbot-driven recommendations, movie details with trailers
- Target: 85% user satisfaction accuracy
