"""
Movie Recommendation System
Implements both collaborative filtering and content-based filtering approaches
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

class MovieRecommendationSystem:
    def __init__(self):
        self.movies_df = None
        self.ratings_df = None
        self.content_similarity_matrix = None
        self.user_item_matrix = None
        self.svd_model = None
        self.movie_features = None
    
    def _find_movie(self, movie_title):
        """
        Helper method to find a movie in the dataset with improved matching
        
        Args:
            movie_title (str): Title to search for
            
        Returns:
            tuple: (movie_row, movie_idx) or (None, None) if not found
        """
        if self.movies_df is None:
            return None, None
            
        try:
            # First try exact match (case insensitive)
            exact_match = self.movies_df[self.movies_df['title'].str.lower() == movie_title.lower()]
            if not exact_match.empty:
                return exact_match.iloc[0], exact_match.index[0]
            
            # Then try partial match with escaped regex
            import re
            escaped_title = re.escape(movie_title)
            partial_match = self.movies_df[self.movies_df['title'].str.contains(
                escaped_title, case=False, na=False, regex=True
            )]
            if not partial_match.empty:
                return partial_match.iloc[0], partial_match.index[0]
                
            # If still not found, try without regex (simple string contains)
            simple_match = self.movies_df[self.movies_df['title'].str.lower().str.contains(
                movie_title.lower(), na=False
            )]
            if not simple_match.empty:
                return simple_match.iloc[0], simple_match.index[0]
                
        except Exception:
            pass
            
        return None, None
        
    def load_sample_data(self):
        """
        Load sample MovieLens-style data for demonstration
        In practice, you would load from actual MovieLens files
        """
        # Sample movies data
        movies_data = {
            'movieId': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            'title': [
                'Toy Story (1995)', 'Jumanji (1995)', 'Grumpier Old Men (1995)',
                'Waiting to Exhale (1995)', 'Father of the Bride Part II (1995)',
                'Heat (1995)', 'Sabrina (1995)', 'Tom and Huck (1995)',
                'Sudden Death (1995)', 'GoldenEye (1995)', 'The American President (1995)',
                'Dracula: Dead and Loving It (1995)', 'Balto (1995)', 'Nixon (1995)',
                'Cutthroat Island (1995)'
            ],
            'genres': [
                'Adventure|Animation|Children|Comedy|Fantasy',
                'Adventure|Children|Fantasy',
                'Comedy|Romance',
                'Comedy|Drama|Romance',
                'Comedy',
                'Action|Crime|Thriller',
                'Comedy|Romance',
                'Adventure|Children',
                'Action',
                'Action|Adventure|Thriller',
                'Comedy|Drama|Romance',
                'Comedy|Horror',
                'Adventure|Animation|Children',
                'Drama',
                'Action|Adventure'
            ]
        }
        
        # Sample ratings data
        ratings_data = {
            'userId': [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5],
            'movieId': [1, 2, 3, 4, 1, 5, 6, 1, 2, 7, 8, 2, 3, 9, 1, 4, 10, 11],
            'rating': [4.0, 3.5, 4.5, 2.0, 5.0, 3.0, 4.0, 4.5, 3.0, 4.0, 3.5, 2.5, 4.0, 3.0, 5.0, 4.5, 3.5, 4.0]
        }
        
        self.movies_df = pd.DataFrame(movies_data)
        self.ratings_df = pd.DataFrame(ratings_data)
        
        print("Sample data loaded successfully!")
        print(f"Movies: {len(self.movies_df)}")
        print(f"Ratings: {len(self.ratings_df)}")
        
    def preprocess_data(self):
        """
        Preprocess the movie and ratings data
        """
        # Create movie features by combining genres
        self.movies_df['features'] = self.movies_df['genres'].str.replace('|', ' ')
        
        # Create user-item matrix for collaborative filtering
        self.user_item_matrix = self.ratings_df.pivot(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        print("Data preprocessing completed!")
        
    def build_content_based_model(self):
        """
        Build content-based filtering model using TF-IDF on movie genres
        """
        # Create TF-IDF vectors for movie features (genres)
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(self.movies_df['features'])
        
        # Calculate cosine similarity between movies
        self.content_similarity_matrix = cosine_similarity(tfidf_matrix)
        
        print("Content-based model built successfully!")
        
    def build_collaborative_filtering_model(self):
        """
        Build collaborative filtering model using matrix factorization (SVD)
        """
        # Convert to sparse matrix for efficiency
        sparse_user_item = csr_matrix(self.user_item_matrix.values)
        
        # Apply SVD for dimensionality reduction
        self.svd_model = TruncatedSVD(n_components=5, random_state=42)
        self.movie_features = self.svd_model.fit_transform(sparse_user_item.T)
        
        print("Collaborative filtering model built successfully!")  
      
    def get_content_based_recommendations(self, movie_title, num_recommendations=5):
        """
        Get recommendations using content-based filtering
        
        Args:
            movie_title (str): Title of the movie user likes
            num_recommendations (int): Number of recommendations to return
            
        Returns:
            list: List of recommended movie titles
        """
        # Find the movie using helper method
        movie_row, movie_idx = self._find_movie(movie_title)
        if movie_row is None:
            return f"Movie '{movie_title}' not found in database"
        
        # Get similarity scores for all movies
        sim_scores = list(enumerate(self.content_similarity_matrix[movie_idx]))
        
        # Sort movies by similarity score
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top recommendations (excluding the input movie itself)
        movie_indices = [i[0] for i in sim_scores[1:num_recommendations+1]]
        
        recommended_movies = self.movies_df.iloc[movie_indices]['title'].tolist()
        return recommended_movies
    
    def get_collaborative_recommendations(self, movie_title, num_recommendations=5):
        """
        Get recommendations using collaborative filtering
        
        Args:
            movie_title (str): Title of the movie user likes
            num_recommendations (int): Number of recommendations to return
            
        Returns:
            list: List of recommended movie titles
        """
        # Find the movie using helper method
        movie_row, _ = self._find_movie(movie_title)
        if movie_row is None:
            return f"Movie '{movie_title}' not found in database"
        
        try:
            movie_id = movie_row['movieId']
            
            # Check if movie exists in user-item matrix
            if movie_id not in self.user_item_matrix.columns:
                return f"Movie '{movie_title}' not found in ratings database"
                
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
        except (KeyError, AttributeError):
            return f"Movie '{movie_title}' not found in ratings database"
        
        # Calculate similarity between movies using the factorized features
        movie_similarities = cosine_similarity([self.movie_features[movie_idx]], 
                                             self.movie_features)[0]
        
        # Get indices of most similar movies
        similar_indices = movie_similarities.argsort()[::-1][1:num_recommendations+1]
        
        # Map back to movie IDs and titles
        similar_movie_ids = [self.user_item_matrix.columns[idx] for idx in similar_indices]
        recommended_movies = []
        
        for movie_id in similar_movie_ids:
            movie_title = self.movies_df[self.movies_df['movieId'] == movie_id]['title'].iloc[0]
            recommended_movies.append(movie_title)
            
        return recommended_movies
    
    def get_hybrid_recommendations(self, movie_title, num_recommendations=5, 
                                 content_weight=0.5, collab_weight=0.5):
        """
        Get recommendations using hybrid approach (combining both methods)
        
        Args:
            movie_title (str): Title of the movie user likes
            num_recommendations (int): Number of recommendations to return
            content_weight (float): Weight for content-based recommendations
            collab_weight (float): Weight for collaborative filtering recommendations
            
        Returns:
            list: List of recommended movie titles
        """
        content_recs = self.get_content_based_recommendations(movie_title, num_recommendations*2)
        collab_recs = self.get_collaborative_recommendations(movie_title, num_recommendations*2)
        
        if isinstance(content_recs, str) or isinstance(collab_recs, str):
            return "Movie not found in database"
        
        # Simple hybrid: combine and deduplicate recommendations
        all_recs = []
        
        # Add content-based recommendations with weight
        for i, movie in enumerate(content_recs):
            score = content_weight * (len(content_recs) - i) / len(content_recs)
            all_recs.append((movie, score))
        
        # Add collaborative recommendations with weight
        for i, movie in enumerate(collab_recs):
            score = collab_weight * (len(collab_recs) - i) / len(collab_recs)
            # Check if movie already in recommendations
            existing = next((item for item in all_recs if item[0] == movie), None)
            if existing:
                # Update score by adding collaborative score
                idx = all_recs.index(existing)
                all_recs[idx] = (movie, existing[1] + score)
            else:
                all_recs.append((movie, score))
        
        # Sort by combined score and return top recommendations
        all_recs.sort(key=lambda x: x[1], reverse=True)
        return [movie[0] for movie in all_recs[:num_recommendations]]
    
    def display_movie_info(self, movie_title):
        """
        Display information about a specific movie
        """
        movie_row, _ = self._find_movie(movie_title)
        if movie_row is None:
            print(f"Movie '{movie_title}' not found")
            return
            
        print(f"\nMovie: {movie_row['title']}")
        print(f"Genres: {movie_row['genres']}")
        
        # Show average rating if available
        movie_ratings = self.ratings_df[self.ratings_df['movieId'] == movie_row['movieId']]
        if not movie_ratings.empty:
            avg_rating = movie_ratings['rating'].mean()
            num_ratings = len(movie_ratings)
            print(f"Average Rating: {avg_rating:.2f} ({num_ratings} ratings)")


def main():
    """
    Main function to demonstrate the movie recommendation system
    """
    print("=== Movie Recommendation System ===\n")
    
    # Initialize the recommendation system
    recommender = MovieRecommendationSystem()
    
    # Load and preprocess data
    print("1. Loading sample data...")
    recommender.load_sample_data()
    
    print("\n2. Preprocessing data...")
    recommender.preprocess_data()
    
    print("\n3. Building content-based model...")
    recommender.build_content_based_model()
    
    print("\n4. Building collaborative filtering model...")
    recommender.build_collaborative_filtering_model()
    
    print("\n" + "="*50)
    print("RECOMMENDATION SYSTEM READY!")
    print("="*50)
    
    # Example usage
    example_movie = "Toy Story"
    
    print(f"\n🎬 User likes: '{example_movie}'")
    recommender.display_movie_info(example_movie)
    
    print(f"\n📋 Content-Based Recommendations:")
    content_recs = recommender.get_content_based_recommendations(example_movie)
    for i, movie in enumerate(content_recs, 1):
        print(f"  {i}. {movie}")
    
    print(f"\n👥 Collaborative Filtering Recommendations:")
    collab_recs = recommender.get_collaborative_recommendations(example_movie)
    for i, movie in enumerate(collab_recs, 1):
        print(f"  {i}. {movie}")
    
    print(f"\n🔄 Hybrid Recommendations:")
    hybrid_recs = recommender.get_hybrid_recommendations(example_movie)
    for i, movie in enumerate(hybrid_recs, 1):
        print(f"  {i}. {movie}")
    
    print("\n" + "="*50)
    print("Example completed! Try with different movies.")
    print("="*50)


if __name__ == "__main__":
    main()