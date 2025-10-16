"""
Simple demo runner for the movie recommendation system
"""

from movie_recommender import MovieRecommendationSystem

def run_demo():
    print("🎬 Movie Recommendation System Demo")
    print("=" * 50)
    
    # Initialize the system
    recommender = MovieRecommendationSystem()
    
    # Setup
    print("Setting up the system...")
    recommender.load_sample_data()
    recommender.preprocess_data()
    recommender.build_content_based_model()
    recommender.build_collaborative_filtering_model()
    
    print("\n✅ System ready!")
    
    # Test with different movies
    test_movies = ["Toy Story", "Heat", "Jumanji"]
    
    for movie in test_movies:
        print(f"\n{'='*60}")
        print(f"🎬 Getting recommendations for: '{movie}'")
        print('='*60)
        
        # Show movie info
        recommender.display_movie_info(movie)
        
        # Content-based recommendations
        print(f"\n📋 Content-Based Recommendations:")
        content_recs = recommender.get_content_based_recommendations(movie, 3)
        if isinstance(content_recs, list):
            for i, rec in enumerate(content_recs, 1):
                print(f"  {i}. {rec}")
        else:
            print(f"  {content_recs}")
        
        # Collaborative filtering recommendations
        print(f"\n👥 Collaborative Filtering Recommendations:")
        collab_recs = recommender.get_collaborative_recommendations(movie, 3)
        if isinstance(collab_recs, list):
            for i, rec in enumerate(collab_recs, 1):
                print(f"  {i}. {rec}")
        else:
            print(f"  {collab_recs}")
        
        # Hybrid recommendations
        print(f"\n🔄 Hybrid Recommendations (Best Overall):")
        hybrid_recs = recommender.get_hybrid_recommendations(movie, 5)
        if isinstance(hybrid_recs, list):
            for i, rec in enumerate(hybrid_recs, 1):
                print(f"  {i}. {rec}")
        else:
            print(f"  {hybrid_recs}")
    
    print(f"\n{'='*60}")
    print("🎉 Demo completed successfully!")
    print("💡 Try running 'python interactive_example.py' for an interactive experience")
    print('='*60)

if __name__ == "__main__":
    run_demo()