# Movie Recommendation System

A comprehensive movie recommendation system implementing both **collaborative filtering** and **content-based filtering** approaches, with a hybrid method that combines both techniques.

## Features

- **Content-Based Filtering**: Recommends movies based on genre similarity using TF-IDF vectorization
- **Collaborative Filtering**: Uses matrix factorization (SVD) to find movies liked by similar users
- **Hybrid Approach**: Combines both methods for improved recommendations
- **Modular Design**: Clean, well-documented code with separate functions for each component
- **Interactive Demo**: Easy-to-use interface for testing recommendations

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 🚀 GUI Applications (Recommended)

**Quick Launcher:**
```bash
python launch_gui.py
```

**Basic GUI:**
```bash
python movie_recommender_gui.py
```

**Advanced GUI (Full Features):**
```bash
python advanced_gui.py
```

### 💻 Console Applications

**Interactive Console:**
```bash
python interactive_example.py
```

**Demo Script:**
```bash
python run_demo.py
```

### 🔧 Programmatic Usage

```python
from movie_recommender import MovieRecommendationSystem

# Initialize the system
recommender = MovieRecommendationSystem()

# Load and setup data
recommender.load_sample_data()
recommender.preprocess_data()
recommender.build_content_based_model()
recommender.build_collaborative_filtering_model()

# Get recommendations
recommendations = recommender.get_hybrid_recommendations("Toy Story", 5)
print(recommendations)
```

## How It Works

### 1. Content-Based Filtering
- Uses movie genres as features
- Creates TF-IDF vectors for each movie
- Calculates cosine similarity between movies
- Recommends movies with similar genre profiles

### 2. Collaborative Filtering
- Creates user-item rating matrix
- Applies Singular Value Decomposition (SVD) for dimensionality reduction
- Finds movies liked by users with similar preferences
- Uses matrix factorization to handle sparse data

### 3. Hybrid Approach
- Combines recommendations from both methods
- Weights and merges results for better accuracy
- Reduces limitations of individual approaches

## Code Structure

```
📁 Movie Recommendation System
├── 🧠 Core System
│   ├── movie_recommender.py          # Main recommendation engine
│   └── requirements.txt              # Python dependencies
│
├── 🖥️ GUI Applications
│   ├── launch_gui.py                 # GUI launcher (choose interface)
│   ├── movie_recommender_gui.py      # Basic GUI version
│   └── advanced_gui.py               # Advanced GUI with analytics
│
├── 💻 Console Applications
│   ├── interactive_example.py        # Interactive console interface
│   └── run_demo.py                   # Automated demo script
│
└── 📚 Documentation
    └── README.md                     # This documentation
```

### Key Classes and Methods

**MovieRecommendationSystem**
- `load_sample_data()`: Loads sample MovieLens-style data
- `preprocess_data()`: Prepares data for modeling
- `build_content_based_model()`: Creates content-based filtering model
- `build_collaborative_filtering_model()`: Creates collaborative filtering model
- `get_content_based_recommendations()`: Returns content-based recommendations
- `get_collaborative_recommendations()`: Returns collaborative filtering recommendations
- `get_hybrid_recommendations()`: Returns hybrid recommendations

## Sample Output

```
🎬 User likes: 'Toy Story'

Movie: Toy Story (1995)
Genres: Adventure|Animation|Children|Comedy|Fantasy
Average Rating: 4.50 (3 ratings)

📋 Content-Based Recommendations:
  1. Balto (1995)
  2. Tom and Huck (1995)
  3. Jumanji (1995)
  4. Cutthroat Island (1995)
  5. GoldenEye (1995)

👥 Collaborative Filtering Recommendations:
  1. Waiting to Exhale (1995)
  2. Grumpier Old Men (1995)
  3. Jumanji (1995)
  4. The American President (1995)
  5. Heat (1995)

🔄 Hybrid Recommendations:
  1. Jumanji (1995)
  2. Balto (1995)
  3. Tom and Huck (1995)
  4. Waiting to Exhale (1995)
  5. Grumpier Old Men (1995)
```

## Extending the System

### Using Real MovieLens Data

To use actual MovieLens data, modify the `load_sample_data()` method:

```python
def load_movielens_data(self, movies_path, ratings_path):
    """Load actual MovieLens dataset"""
    self.movies_df = pd.read_csv(movies_path)
    self.ratings_df = pd.read_csv(ratings_path)
```

### Adding More Features

You can enhance the content-based filtering by including:
- Movie descriptions/plots
- Director and cast information
- Release year
- Movie tags

### Improving Collaborative Filtering

Consider implementing:
- User-based collaborative filtering
- Item-based collaborative filtering
- Deep learning approaches (Neural Collaborative Filtering)
- Implicit feedback handling

## Technical Details

- **TF-IDF Vectorization**: Converts movie genres into numerical features
- **Cosine Similarity**: Measures similarity between movies/users
- **SVD (Singular Value Decomposition)**: Reduces dimensionality and handles sparsity
- **Hybrid Weighting**: Combines multiple recommendation approaches

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **scipy**: Scientific computing utilities
- **matplotlib**: Data visualization (for advanced GUI)
- **tkinter**: GUI framework (built-in with Python)

## GUI Features

### 🖥️ Basic GUI
- Clean, simple interface
- Movie selection dropdown
- Method selection (Content-Based, Collaborative, Hybrid)
- Real-time recommendations
- Detailed results display

### 🚀 Advanced GUI
- **Multi-tab interface** with organized features
- **Analytics dashboard** with data visualizations
- **Method comparison** side-by-side
- **Interactive charts** showing:
  - Genre distribution
  - Rating patterns
  - User behavior analytics
  - Movie statistics
- **Customizable recommendations** (3-10 movies)
- **Enhanced styling** with modern dark theme