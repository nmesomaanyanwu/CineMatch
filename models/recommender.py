import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import re

class MovieRecommender:
    def __init__(self, data_path='data/movies.csv'):
        self.df = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.user_movie_matrix = None
        self.user_similarity = None
        self.load_and_process_data(data_path)
        
    def load_and_process_data(self, data_path):
        self.df = pd.read_csv(data_path)
        
        self.df['movie_id'] = self.df['movie_id'].astype(int)
        self.df['rating'] = pd.to_numeric(self.df['rating'], errors='coerce')
        self.df['year'] = pd.to_numeric(self.df['year'], errors='coerce')
        
        self.df = self.df.dropna(subset=['title', 'genres', 'description'])
        
        self.df['genres'] = self.df['genres'].fillna('')
        self.df['description'] = self.df['description'].fillna('')
        self.df['director'] = self.df['director'].fillna('Unknown')
        self.df['cast'] = self.df['cast'].fillna('Unknown')
        
        self.df['combined_features'] = (
            self.df['genres'].str.replace('|', ' ') + ' ' +
            self.df['description'] + ' ' +
            self.df['director'] + ' ' +
            self.df['cast']
        )
        
        self.build_similarity_matrix()
        self.build_collaborative_filtering()
        
    def build_similarity_matrix(self):
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = tfidf.fit_transform(self.df['combined_features'])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
    
    def build_collaborative_filtering(self):
        np.random.seed(42)
        
        num_users = 1000
        num_movies = len(self.df)
        
        user_movie_ratings = np.zeros((num_users, num_movies))
        
        for user_id in range(num_users):
            user_seed = user_id * 7 + 13
            np.random.seed(user_seed)
            
            num_ratings = np.random.randint(20, 100)
            movie_indices = np.random.choice(num_movies, size=num_ratings, replace=False)
            
            genre_preferences = {}
            for genre in ['Action', 'Comedy', 'Drama', 'Romance', 'Thriller', 'Sci-Fi']:
                genre_preferences[genre] = np.random.uniform(0.5, 1.5)
            
            for movie_idx in movie_indices:
                base_rating = self.df.iloc[movie_idx]['rating']
                movie_genres = self.df.iloc[movie_idx]['genres'].split('|')
                
                genre_boost = 1.0
                for genre in movie_genres:
                    if genre in genre_preferences:
                        genre_boost *= genre_preferences[genre]
                
                noise = np.random.normal(0, 0.8)
                user_rating = base_rating * min(genre_boost, 1.3) + noise
                user_rating = max(1.0, min(10.0, user_rating))
                user_movie_ratings[user_id, movie_idx] = user_rating
        
        self.user_movie_matrix = user_movie_ratings
        
        user_movie_ratings_normalized = user_movie_ratings.copy()
        for i in range(num_users):
            rated_indices = user_movie_ratings[i] > 0
            if rated_indices.any():
                mean_rating = user_movie_ratings[i, rated_indices].mean()
                user_movie_ratings_normalized[i, rated_indices] -= mean_rating
        
        self.user_similarity = cosine_similarity(user_movie_ratings_normalized)
        
    def get_content_based_recommendations(self, movie_id, n=10):
        try:
            idx = self.df[self.df['movie_id'] == movie_id].index[0]
            sim_scores = list(enumerate(self.cosine_sim[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:n+1]
            movie_indices = [i[0] for i in sim_scores]
            
            recommendations = self.df.iloc[movie_indices][['movie_id', 'title', 'genres', 'rating', 'year', 'poster_url']].copy()
            recommendations['similarity_score'] = [score[1] for score in sim_scores]
            
            return recommendations.to_dict('records')
        except IndexError:
            return []
    
    def get_recommendations_by_genres(self, genres_list, n=20, min_rating=7.0):
        if not genres_list:
            return self.get_top_rated_movies(n)
        
        genre_pattern = '|'.join([re.escape(g) for g in genres_list])
        filtered_df = self.df[self.df['genres'].str.contains(genre_pattern, case=False, na=False)]
        
        filtered_df = filtered_df[filtered_df['rating'] >= min_rating]
        
        recommendations = filtered_df.nlargest(n, 'rating')[['movie_id', 'title', 'genres', 'rating', 'year', 'description', 'poster_url', 'trailer_link']].copy()
        
        return recommendations.to_dict('records')
    
    def get_recommendations_by_mood(self, mood, n=15):
        mood_genre_mapping = {
            'happy': ['Comedy', 'Romance', 'Animation', 'Family', 'Adventure'],
            'sad': ['Drama', 'Romance'],
            'excited': ['Action', 'Adventure', 'Thriller', 'Sci-Fi'],
            'relaxed': ['Comedy', 'Romance', 'Animation', 'Family'],
            'scared': ['Horror', 'Thriller', 'Mystery'],
            'motivated': ['Biography', 'Sport', 'Drama'],
            'thoughtful': ['Drama', 'Mystery', 'Sci-Fi', 'Biography'],
            'romantic': ['Romance', 'Drama', 'Comedy'],
            'adventurous': ['Adventure', 'Action', 'Fantasy', 'Sci-Fi'],
            'nostalgic': ['Drama', 'Biography', 'Family']
        }
        
        mood_lower = mood.lower()
        genres = []
        for mood_key, mood_genres in mood_genre_mapping.items():
            if mood_key in mood_lower:
                genres.extend(mood_genres)
                break
        
        if not genres:
            genres = mood_genre_mapping.get('happy', ['Comedy', 'Drama'])
        
        return self.get_recommendations_by_genres(genres, n=n, min_rating=7.0)
    
    def get_top_rated_movies(self, n=20):
        top_movies = self.df.nlargest(n, 'rating')[['movie_id', 'title', 'genres', 'rating', 'year', 'description', 'poster_url', 'trailer_link']].copy()
        return top_movies.to_dict('records')
    
    def get_movie_by_id(self, movie_id):
        movie = self.df[self.df['movie_id'] == movie_id]
        if not movie.empty:
            return movie.iloc[0].to_dict()
        return None
    
    def search_movies(self, query, n=20):
        query_lower = query.lower()
        
        matching_movies = self.df[
            self.df['title'].str.lower().str.contains(query_lower, na=False) |
            self.df['genres'].str.lower().str.contains(query_lower, na=False) |
            self.df['description'].str.lower().str.contains(query_lower, na=False) |
            self.df['director'].str.lower().str.contains(query_lower, na=False)
        ]
        
        results = matching_movies.nlargest(n, 'rating')[['movie_id', 'title', 'genres', 'rating', 'year', 'description', 'poster_url', 'trailer_link']].copy()
        
        return results.to_dict('records')
    
    def get_random_movies(self, n=10):
        random_movies = self.df.sample(n=min(n, len(self.df)))[['movie_id', 'title', 'genres', 'rating', 'year', 'poster_url']].copy()
        return random_movies.to_dict('records')
    
    def get_collaborative_recommendations(self, user_id, n=10):
        if user_id >= len(self.user_movie_matrix):
            user_id = user_id % len(self.user_movie_matrix)
        
        user_ratings = self.user_movie_matrix[user_id]
        
        unrated_movies = np.where(user_ratings == 0)[0]
        
        if len(unrated_movies) == 0:
            return self.get_top_rated_movies(n)
        
        similar_users = self.user_similarity[user_id]
        top_similar_users = np.argsort(similar_users)[::-1][1:51]
        
        predicted_ratings = np.zeros(len(self.df))
        
        for movie_idx in unrated_movies:
            weighted_sum = 0
            similarity_sum = 0
            
            for similar_user_id in top_similar_users:
                if self.user_movie_matrix[similar_user_id, movie_idx] > 0:
                    similarity = similar_users[similar_user_id]
                    weighted_sum += similarity * self.user_movie_matrix[similar_user_id, movie_idx]
                    similarity_sum += abs(similarity)
            
            if similarity_sum > 0:
                predicted_ratings[movie_idx] = weighted_sum / similarity_sum
        
        top_movie_indices = np.argsort(predicted_ratings)[::-1][:n]
        top_movie_indices = [idx for idx in top_movie_indices if predicted_ratings[idx] > 0][:n]
        
        if len(top_movie_indices) == 0:
            return self.get_top_rated_movies(n)
        
        recommendations = self.df.iloc[top_movie_indices][['movie_id', 'title', 'genres', 'rating', 'year', 'description', 'poster_url', 'trailer_link']].copy()
        recommendations['predicted_rating'] = [predicted_ratings[idx] for idx in top_movie_indices]
        
        return recommendations.to_dict('records')
    
    def get_hybrid_recommendations(self, user_id, n=20):
        collaborative_recs = self.get_collaborative_recommendations(user_id, n=n)
        
        if collaborative_recs:
            sample_movie_id = collaborative_recs[0]['movie_id']
            content_recs = self.get_content_based_recommendations(sample_movie_id, n=n)
        else:
            content_recs = self.get_top_rated_movies(n)
        
        collaborative_ids = {movie['movie_id'] for movie in collaborative_recs}
        content_ids = {movie['movie_id'] for movie in content_recs}
        
        hybrid_results = []
        
        for movie in collaborative_recs[:n//2]:
            hybrid_results.append(movie)
        
        for movie in content_recs:
            if movie['movie_id'] not in collaborative_ids and len(hybrid_results) < n:
                hybrid_results.append(movie)
        
        return hybrid_results[:n]
