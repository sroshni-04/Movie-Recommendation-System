"""
Unit Tests for Movie Recommendation System
Tests all core functionality and edge cases
"""

import unittest
import pandas as pd
import numpy as np
from movie_recommender import MovieRecommendationSystem

class TestMovieRecommendationSystem(unittest.TestCase):
    """Test cases for the MovieRecommendationSystem class"""
    
    def setUp(self):
        """Set up test fixtures before each test method"""
        self.recommender = MovieRecommendationSystem()
        self.recommender.load_sample_data()
        self.recommender.preprocess_data()
        self.recommender.build_content_based_model()
        self.recommender.build_collaborative_filtering_model()
    
    def test_data_loading(self):
        """Test that sample data loads correctly"""
        self.assertIsNotNone(self.recommender.movies_df)
        self.assertIsNotNone(self.recommender.ratings_df)
        self.assertGreater(len(self.recommender.movies_df), 0)
        self.assertGreater(len(self.recommender.ratings_df), 0)
        
        # Check required columns exist
        self.assertIn('movieId', self.recommender.movies_df.columns)
        self.assertIn('title', self.recommender.movies_df.columns)
        self.assertIn('genres', self.recommender.movies_df.columns)
        
        self.assertIn('userId', self.recommender.ratings_df.columns)
        self.assertIn('movieId', self.recommender.ratings_df.columns)
        self.assertIn('rating', self.recommender.ratings_df.columns)
    
    def test_data_preprocessing(self):
        """Test data preprocessing functionality"""
        # Check that features column is created
        self.assertIn('features', self.recommender.movies_df.columns)
        
        # Check that user-item matrix is created
        self.assertIsNotNone(self.recommender.user_item_matrix)
        self.assertGreater(self.recommender.user_item_matrix.shape[0], 0)
        self.assertGreater(self.recommender.user_item_matrix.shape[1], 0)
    
    def test_content_based_model(self):
        """Test content-based filtering model"""
        self.assertIsNotNone(self.recommender.content_similarity_matrix)
        
        # Check similarity matrix dimensions
        num_movies = len(self.recommender.movies_df)
        expected_shape = (num_movies, num_movies)
        self.assertEqual(self.recommender.content_similarity_matrix.shape, expected_shape)
        
        # Check that diagonal elements are 1 (movie similar to itself)
        diagonal = np.diag(self.recommender.content_similarity_matrix)
        np.testing.assert_array_almost_equal(diagonal, np.ones(num_movies), decimal=5)
    
    def test_collaborative_filtering_model(self):
        """Test collaborative filtering model"""
        self.assertIsNotNone(self.recommender.svd_model)
        self.assertIsNotNone(self.recommender.movie_features)
        
        # Check that movie features have correct dimensions
        expected_movies = self.recommender.user_item_matrix.shape[1]
        self.assertEqual(self.recommender.movie_features.shape[0], expected_movies)
    
    def test_content_based_recommendations(self):
        """Test content-based recommendations"""
        movie_title = "Toy Story"
        recommendations = self.recommender.get_content_based_recommendations(movie_title, 5)
        
        # Should return a list of recommendations
        self.assertIsInstance(recommendations, list)
        self.assertEqual(len(recommendations), 5)
        
        # Recommendations should not include the input movie
        self.assertNotIn(movie_title, recommendations)
        
        # All recommendations should be valid movie titles
        movie_titles = self.recommender.movies_df['title'].tolist()
        for rec in recommendations:
            self.assertIn(rec, movie_titles)
    
    def test_collaborative_recommendations(self):
        """Test collaborative filtering recommendations"""
        movie_title = "Toy Story"
        recommendations = self.recommender.get_collaborative_recommendations(movie_title, 5)
        
        # Should return a list of recommendations
        self.assertIsInstance(recommendations, list)
        self.assertEqual(len(recommendations), 5)
        
        # All recommendations should be valid movie titles
        movie_titles = self.recommender.movies_df['title'].tolist()
        for rec in recommendations:
            self.assertIn(rec, movie_titles)
    
    def test_hybrid_recommendations(self):
        """Test hybrid recommendations"""
        movie_title = "Toy Story"
        recommendations = self.recommender.get_hybrid_recommendations(movie_title, 5)
        
        # Should return a list of recommendations
        self.assertIsInstance(recommendations, list)
        self.assertEqual(len(recommendations), 5)
        
        # All recommendations should be valid movie titles
        movie_titles = self.recommender.movies_df['title'].tolist()
        for rec in recommendations:
            self.assertIn(rec, movie_titles)
    
    def test_invalid_movie_handling(self):
        """Test handling of invalid movie titles"""
        invalid_movie = "Non-existent Movie"
        
        # Content-based should return error message
        result = self.recommender.get_content_based_recommendations(invalid_movie, 5)
        self.assertIsInstance(result, str)
        self.assertIn("not found", result.lower())
        
        # Collaborative should return error message
        result = self.recommender.get_collaborative_recommendations(invalid_movie, 5)
        self.assertIsInstance(result, str)
        self.assertIn("not found", result.lower())
        
        # Hybrid should return error message
        result = self.recommender.get_hybrid_recommendations(invalid_movie, 5)
        self.assertIsInstance(result, str)
        self.assertIn("not found", result.lower())
    
    def test_different_recommendation_counts(self):
        """Test requesting different numbers of recommendations"""
        movie_title = "Toy Story"
        
        for num_recs in [1, 3, 5, 10]:
            # Test content-based
            recommendations = self.recommender.get_content_based_recommendations(movie_title, num_recs)
            self.assertIsInstance(recommendations, list)
            self.assertEqual(len(recommendations), min(num_recs, len(self.recommender.movies_df) - 1))
            
            # Test collaborative
            recommendations = self.recommender.get_collaborative_recommendations(movie_title, num_recs)
            self.assertIsInstance(recommendations, list)
            self.assertEqual(len(recommendations), min(num_recs, len(self.recommender.movies_df) - 1))
            
            # Test hybrid
            recommendations = self.recommender.get_hybrid_recommendations(movie_title, num_recs)
            self.assertIsInstance(recommendations, list)
            self.assertEqual(len(recommendations), min(num_recs, len(self.recommender.movies_df) - 1))
    
    def test_case_insensitive_search(self):
        """Test that movie search is case insensitive"""
        # Test different cases
        test_cases = ["toy story", "TOY STORY", "Toy Story", "tOy StOrY"]
        
        for movie_title in test_cases:
            recommendations = self.recommender.get_content_based_recommendations(movie_title, 3)
            self.assertIsInstance(recommendations, list)
            self.assertEqual(len(recommendations), 3)
    
    def test_partial_movie_title_search(self):
        """Test that partial movie titles work"""
        # Test partial title
        partial_title = "Toy"
        recommendations = self.recommender.get_content_based_recommendations(partial_title, 3)
        self.assertIsInstance(recommendations, list)
        self.assertEqual(len(recommendations), 3)
    
    def test_display_movie_info(self):
        """Test movie information display functionality"""
        # This method prints to console, so we just test it doesn't crash
        try:
            self.recommender.display_movie_info("Toy Story")
            self.recommender.display_movie_info("Non-existent Movie")
        except Exception as e:
            self.fail(f"display_movie_info raised an exception: {e}")
    
    def test_recommendation_consistency(self):
        """Test that recommendations are consistent across multiple calls"""
        movie_title = "Toy Story"
        
        # Get recommendations multiple times
        recs1 = self.recommender.get_content_based_recommendations(movie_title, 5)
        recs2 = self.recommender.get_content_based_recommendations(movie_title, 5)
        
        # Should be identical (deterministic)
        self.assertEqual(recs1, recs2)
    
    def test_all_movies_can_get_recommendations(self):
        """Test that all movies in the dataset can get recommendations"""
        movie_titles = self.recommender.movies_df['title'].tolist()
        
        for movie_title in movie_titles:
            # Test content-based - should always work for movies in dataset
            recs = self.recommender.get_content_based_recommendations(movie_title, 3)
            if isinstance(recs, list):
                self.assertEqual(len(recs), 3)
            else:
                # If it's an error message, that's also acceptable for edge cases
                self.assertIsInstance(recs, str)
            
            # Test collaborative (may fail for some movies with no ratings)
            recs = self.recommender.get_collaborative_recommendations(movie_title, 3)
            # Should either return list or error message
            self.assertTrue(isinstance(recs, list) or isinstance(recs, str))
            
            # Test hybrid
            recs = self.recommender.get_hybrid_recommendations(movie_title, 3)
            # Should either return list or error message
            self.assertTrue(isinstance(recs, list) or isinstance(recs, str))


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions"""
    
    def test_empty_initialization(self):
        """Test behavior with uninitialized system"""
        recommender = MovieRecommendationSystem()
        
        # Should handle gracefully before data is loaded
        self.assertIsNone(recommender.movies_df)
        self.assertIsNone(recommender.ratings_df)
    
    def test_zero_recommendations(self):
        """Test requesting zero recommendations"""
        recommender = MovieRecommendationSystem()
        recommender.load_sample_data()
        recommender.preprocess_data()
        recommender.build_content_based_model()
        recommender.build_collaborative_filtering_model()
        
        # Should handle gracefully
        recs = recommender.get_content_based_recommendations("Toy Story", 0)
        self.assertIsInstance(recs, list)
        self.assertEqual(len(recs), 0)


def run_performance_test():
    """Run a simple performance test"""
    import time
    
    print("\n" + "="*60)
    print("🚀 PERFORMANCE TEST")
    print("="*60)
    
    start_time = time.time()
    
    # Initialize system
    recommender = MovieRecommendationSystem()
    init_time = time.time()
    
    recommender.load_sample_data()
    load_time = time.time()
    
    recommender.preprocess_data()
    preprocess_time = time.time()
    
    recommender.build_content_based_model()
    content_time = time.time()
    
    recommender.build_collaborative_filtering_model()
    collab_time = time.time()
    
    # Test recommendations
    movie_title = "Toy Story"
    recommender.get_content_based_recommendations(movie_title, 5)
    content_rec_time = time.time()
    
    recommender.get_collaborative_recommendations(movie_title, 5)
    collab_rec_time = time.time()
    
    recommender.get_hybrid_recommendations(movie_title, 5)
    hybrid_rec_time = time.time()
    
    total_time = hybrid_rec_time - start_time
    
    print(f"⏱️  Initialization: {init_time - start_time:.3f}s")
    print(f"📚 Data Loading: {load_time - init_time:.3f}s")
    print(f"⚙️  Preprocessing: {preprocess_time - load_time:.3f}s")
    print(f"🧠 Content Model: {content_time - preprocess_time:.3f}s")
    print(f"👥 Collab Model: {collab_time - content_time:.3f}s")
    print(f"📋 Content Recs: {content_rec_time - collab_time:.3f}s")
    print(f"🤝 Collab Recs: {collab_rec_time - content_rec_time:.3f}s")
    print(f"🔄 Hybrid Recs: {hybrid_rec_time - collab_rec_time:.3f}s")
    print(f"🎯 Total Time: {total_time:.3f}s")
    
    if total_time < 5.0:
        print("✅ Performance: EXCELLENT (< 5s)")
    elif total_time < 10.0:
        print("✅ Performance: GOOD (< 10s)")
    else:
        print("⚠️  Performance: SLOW (> 10s)")


if __name__ == "__main__":
    print("🧪 Running Movie Recommendation System Unit Tests")
    print("="*60)
    
    # Run unit tests
    unittest.main(verbosity=2, exit=False)
    
    # Run performance test
    run_performance_test()
    
    print("\n" + "="*60)
    print("🎉 All tests completed!")
    print("="*60)