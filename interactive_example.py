"""
Interactive example showing how to use the Movie Recommendation System
"""

from movie_recommender import MovieRecommendationSystem

def interactive_demo():
    """
    Interactive demonstration of the movie recommendation system
    """
    print("🎬 Welcome to the Movie Recommendation System!")
    print("=" * 50)
    
    # Initialize and setup the system
    recommender = MovieRecommendationSystem()
    
    print("Setting up the recommendation system...")
    recommender.load_sample_data()
    recommender.preprocess_data()
    recommender.build_content_based_model()
    recommender.build_collaborative_filtering_model()
    
    print("\n✅ System ready!")
    
    # Show available movies
    print("\n📚 Available movies in our database:")
    for idx, movie in enumerate(recommender.movies_df['title'], 1):
        print(f"  {idx:2d}. {movie}")
    
    print("\n" + "=" * 50)
    
    while True:
        print("\nWhat would you like to do?")
        print("1. Get recommendations for a movie")
        print("2. View movie information")
        print("3. Compare recommendation methods")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            movie_name = input("\nEnter a movie you like (or part of the title): ").strip()
            if movie_name:
                get_recommendations_for_movie(recommender, movie_name)
        
        elif choice == '2':
            movie_name = input("\nEnter movie name to view info: ").strip()
            if movie_name:
                recommender.display_movie_info(movie_name)
        
        elif choice == '3':
            movie_name = input("\nEnter a movie to compare recommendation methods: ").strip()
            if movie_name:
                compare_methods(recommender, movie_name)
        
        elif choice == '4':
            print("\n👋 Thanks for using the Movie Recommendation System!")
            break
        
        else:
            print("❌ Invalid choice. Please try again.")

def get_recommendations_for_movie(recommender, movie_name):
    """Get and display recommendations for a given movie"""
    print(f"\n🎯 Getting recommendations for movies like '{movie_name}'...")
    
    # Show movie info first
    recommender.display_movie_info(movie_name)
    
    print(f"\n🔄 Hybrid Recommendations (Best Overall):")
    hybrid_recs = recommender.get_hybrid_recommendations(movie_name, 5)
    
    if isinstance(hybrid_recs, str):
        print(f"❌ {hybrid_recs}")
        return
    
    for i, movie in enumerate(hybrid_recs, 1):
        print(f"  {i}. {movie}")

def compare_methods(recommender, movie_name):
    """Compare different recommendation methods for a movie"""
    print(f"\n🔍 Comparing recommendation methods for '{movie_name}':")
    
    # Content-based recommendations
    print(f"\n📋 Content-Based (Genre similarity):")
    content_recs = recommender.get_content_based_recommendations(movie_name, 3)
    if isinstance(content_recs, list):
        for i, movie in enumerate(content_recs, 1):
            print(f"  {i}. {movie}")
    else:
        print(f"  ❌ {content_recs}")
    
    # Collaborative filtering recommendations
    print(f"\n👥 Collaborative Filtering (User behavior):")
    collab_recs = recommender.get_collaborative_recommendations(movie_name, 3)
    if isinstance(collab_recs, list):
        for i, movie in enumerate(collab_recs, 1):
            print(f"  {i}. {movie}")
    else:
        print(f"  ❌ {collab_recs}")
    
    # Hybrid recommendations
    print(f"\n🔄 Hybrid (Combined approach):")
    hybrid_recs = recommender.get_hybrid_recommendations(movie_name, 3)
    if isinstance(hybrid_recs, list):
        for i, movie in enumerate(hybrid_recs, 1):
            print(f"  {i}. {movie}")
    else:
        print(f"  ❌ {hybrid_recs}")

if __name__ == "__main__":
    interactive_demo()