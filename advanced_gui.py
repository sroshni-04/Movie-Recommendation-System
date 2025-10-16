"""
Advanced Movie Recommendation System GUI
Enhanced version with more features and better styling
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from movie_recommender import MovieRecommendationSystem

class AdvancedMovieRecommenderGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎬 Advanced Movie Recommendation System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1a1a1a')
        
        # Configure style
        self.setup_styles()
        
        # Initialize the recommendation system
        self.recommender = None
        self.is_system_ready = False
        
        # Create notebook for tabs
        self.create_notebook()
        
        # Initialize the system in background
        self.initialize_system()
    
    def setup_styles(self):
        """Setup custom styles for ttk widgets"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure styles
        style.configure('Title.TLabel', 
                       background='#1a1a1a', 
                       foreground='#ffffff', 
                       font=('Arial', 16, 'bold'))
        
        style.configure('Heading.TLabel', 
                       background='#2d2d2d', 
                       foreground='#ffffff', 
                       font=('Arial', 12, 'bold'))
        
        style.configure('Custom.TNotebook', 
                       background='#1a1a1a',
                       borderwidth=0)
        
        style.configure('Custom.TNotebook.Tab', 
                       background='#2d2d2d',
                       foreground='#ffffff',
                       padding=[20, 10])
    
    def create_notebook(self):
        """Create the main notebook with tabs"""
        self.notebook = ttk.Notebook(self.root, style='Custom.TNotebook')
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs
        self.create_recommendation_tab()
        self.create_comparison_tab()
        self.create_analytics_tab()
        self.create_about_tab()
    
    def create_recommendation_tab(self):
        """Create the main recommendation tab"""
        self.rec_frame = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.rec_frame, text='🎯 Get Recommendations')
        
        # Title
        title_label = tk.Label(
            self.rec_frame,
            text="🎬 Movie Recommendations",
            font=('Arial', 20, 'bold'),
            fg='#ffffff',
            bg='#2d2d2d'
        )
        title_label.pack(pady=20)
        
        # Status
        self.status_label = tk.Label(
            self.rec_frame,
            text="🔄 Initializing system...",
            font=('Arial', 12),
            fg='#ffa500',
            bg='#2d2d2d'
        )
        self.status_label.pack(pady=10)
        
        # Input frame
        input_frame = tk.Frame(self.rec_frame, bg='#3d3d3d', relief='raised', bd=2)
        input_frame.pack(pady=20, padx=40, fill='x')
        
        # Movie selection
        tk.Label(
            input_frame,
            text="Select a movie:",
            font=('Arial', 14, 'bold'),
            fg='#ffffff',
            bg='#3d3d3d'
        ).pack(pady=(20, 5), anchor='w', padx=20)
        
        self.movie_var = tk.StringVar()
        self.movie_dropdown = ttk.Combobox(
            input_frame,
            textvariable=self.movie_var,
            font=('Arial', 12),
            state='readonly',
            width=60
        )
        self.movie_dropdown.pack(pady=(0, 20), padx=20, fill='x')
        
        # Method selection
        tk.Label(
            input_frame,
            text="Recommendation method:",
            font=('Arial', 14, 'bold'),
            fg='#ffffff',
            bg='#3d3d3d'
        ).pack(pady=(0, 5), anchor='w', padx=20)
        
        self.method_var = tk.StringVar(value="hybrid")
        
        method_frame = tk.Frame(input_frame, bg='#3d3d3d')
        method_frame.pack(pady=(0, 20), padx=20, fill='x')
        
        methods = [
            ("🔄 Hybrid (Recommended)", "hybrid"),
            ("📋 Content-Based", "content"),
            ("👥 Collaborative Filtering", "collaborative")
        ]
        
        for text, value in methods:
            rb = tk.Radiobutton(
                method_frame,
                text=text,
                variable=self.method_var,
                value=value,
                font=('Arial', 11),
                fg='#ffffff',
                bg='#3d3d3d',
                selectcolor='#4CAF50',
                activebackground='#3d3d3d',
                activeforeground='#ffffff'
            )
            rb.pack(side='left', padx=15)
        
        # Number of recommendations
        tk.Label(
            input_frame,
            text="Number of recommendations:",
            font=('Arial', 14, 'bold'),
            fg='#ffffff',
            bg='#3d3d3d'
        ).pack(pady=(0, 5), anchor='w', padx=20)
        
        self.num_recs_var = tk.IntVar(value=5)
        num_frame = tk.Frame(input_frame, bg='#3d3d3d')
        num_frame.pack(pady=(0, 20), padx=20, fill='x')
        
        tk.Scale(
            num_frame,
            from_=3,
            to=10,
            orient='horizontal',
            variable=self.num_recs_var,
            font=('Arial', 10),
            fg='#ffffff',
            bg='#3d3d3d',
            highlightbackground='#3d3d3d',
            troughcolor='#4CAF50'
        ).pack(side='left')
        
        # Get recommendations button
        self.recommend_button = tk.Button(
            input_frame,
            text="🎯 Get Recommendations",
            command=self.get_recommendations,
            font=('Arial', 14, 'bold'),
            bg='#4CAF50',
            fg='white',
            relief='raised',
            bd=3,
            padx=30,
            pady=15,
            state='disabled'
        )
        self.recommend_button.pack(pady=20)
        
        # Results
        results_frame = tk.Frame(self.rec_frame, bg='#3d3d3d', relief='raised', bd=2)
        results_frame.pack(pady=20, padx=40, fill='both', expand=True)
        
        tk.Label(
            results_frame,
            text="📋 Results:",
            font=('Arial', 14, 'bold'),
            fg='#ffffff',
            bg='#3d3d3d'
        ).pack(pady=(10, 5), anchor='w', padx=20)
        
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            font=('Arial', 11),
            bg='#ffffff',
            fg='#000000',
            relief='sunken',
            bd=2,
            wrap='word'
        )
        self.results_text.pack(pady=(0, 20), padx=20, fill='both', expand=True)
    
    def create_comparison_tab(self):
        """Create the method comparison tab"""
        self.comp_frame = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.comp_frame, text='📊 Compare Methods')
        
        # Title
        title_label = tk.Label(
            self.comp_frame,
            text="📊 Method Comparison",
            font=('Arial', 20, 'bold'),
            fg='#ffffff',
            bg='#2d2d2d'
        )
        title_label.pack(pady=20)
        
        # Input
        input_frame = tk.Frame(self.comp_frame, bg='#3d3d3d', relief='raised', bd=2)
        input_frame.pack(pady=20, padx=40, fill='x')
        
        tk.Label(
            input_frame,
            text="Select a movie to compare recommendation methods:",
            font=('Arial', 14, 'bold'),
            fg='#ffffff',
            bg='#3d3d3d'
        ).pack(pady=(20, 10), padx=20)
        
        self.comp_movie_var = tk.StringVar()
        self.comp_movie_dropdown = ttk.Combobox(
            input_frame,
            textvariable=self.comp_movie_var,
            font=('Arial', 12),
            state='readonly',
            width=60
        )
        self.comp_movie_dropdown.pack(pady=(0, 20), padx=20, fill='x')
        
        self.compare_button = tk.Button(
            input_frame,
            text="🔍 Compare Methods",
            command=self.compare_methods,
            font=('Arial', 14, 'bold'),
            bg='#2196F3',
            fg='white',
            relief='raised',
            bd=3,
            padx=30,
            pady=15,
            state='disabled'
        )
        self.compare_button.pack(pady=20)
        
        # Results
        self.comp_results = scrolledtext.ScrolledText(
            self.comp_frame,
            font=('Arial', 11),
            bg='#ffffff',
            fg='#000000',
            relief='sunken',
            bd=2,
            wrap='word'
        )
        self.comp_results.pack(pady=20, padx=40, fill='both', expand=True)
    
    def create_analytics_tab(self):
        """Create the analytics tab with visualizations"""
        self.analytics_frame = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.analytics_frame, text='📈 Analytics')
        
        # Title
        title_label = tk.Label(
            self.analytics_frame,
            text="📈 System Analytics",
            font=('Arial', 20, 'bold'),
            fg='#ffffff',
            bg='#2d2d2d'
        )
        title_label.pack(pady=20)
        
        # Analytics content will be added when system is ready
        self.analytics_content = tk.Frame(self.analytics_frame, bg='#2d2d2d')
        self.analytics_content.pack(fill='both', expand=True, padx=20, pady=20)
    
    def create_about_tab(self):
        """Create the about tab"""
        self.about_frame = tk.Frame(self.notebook, bg='#2d2d2d')
        self.notebook.add(self.about_frame, text='ℹ️ About')
        
        # About content
        about_text = """
🎬 Advanced Movie Recommendation System

This application uses machine learning to provide personalized movie recommendations.

🔧 Technologies Used:
• Content-Based Filtering: Analyzes movie features (genres, etc.)
• Collaborative Filtering: Uses user rating patterns
• Hybrid Approach: Combines both methods for better accuracy
• TF-IDF Vectorization: For text feature extraction
• Singular Value Decomposition (SVD): For matrix factorization
• Cosine Similarity: For measuring movie/user similarity

📊 Features:
• Multiple recommendation algorithms
• Method comparison
• Interactive GUI
• Real-time analytics
• Customizable number of recommendations

🎯 How It Works:
1. Content-Based: Finds movies similar to your selection based on genres
2. Collaborative: Finds movies liked by users with similar preferences
3. Hybrid: Intelligently combines both approaches

💡 Tips:
• Try different methods to see how they compare
• Hybrid method usually provides the best results
• More user data would improve collaborative filtering accuracy

🔬 Built with Python, tkinter, scikit-learn, and matplotlib
        """
        
        about_label = tk.Label(
            self.about_frame,
            text=about_text,
            font=('Arial', 11),
            fg='#ffffff',
            bg='#2d2d2d',
            justify='left',
            wraplength=800
        )
        about_label.pack(pady=40, padx=40)
    
    def initialize_system(self):
        """Initialize the recommendation system"""
        def init_thread():
            try:
                self.recommender = MovieRecommendationSystem()
                
                self.root.after(0, lambda: self.status_label.config(
                    text="📚 Loading movie database...", fg='#ffa500'
                ))
                
                self.recommender.load_sample_data()
                
                self.root.after(0, lambda: self.status_label.config(
                    text="⚙️ Preprocessing data...", fg='#ffa500'
                ))
                
                self.recommender.preprocess_data()
                
                self.root.after(0, lambda: self.status_label.config(
                    text="🧠 Training AI models...", fg='#ffa500'
                ))
                
                self.recommender.build_content_based_model()
                self.recommender.build_collaborative_filtering_model()
                
                # Populate dropdowns
                movies = self.recommender.movies_df['title'].tolist()
                self.root.after(0, lambda: self.movie_dropdown.config(values=movies))
                self.root.after(0, lambda: self.comp_movie_dropdown.config(values=movies))
                self.root.after(0, lambda: self.movie_var.set(movies[0]))
                self.root.after(0, lambda: self.comp_movie_var.set(movies[0]))
                
                # Enable buttons
                self.is_system_ready = True
                self.root.after(0, lambda: self.recommend_button.config(state='normal'))
                self.root.after(0, lambda: self.compare_button.config(state='normal'))
                
                self.root.after(0, lambda: self.status_label.config(
                    text="✅ System ready! All features available.", fg='#4CAF50'
                ))
                
                # Create analytics
                self.root.after(0, self.create_analytics)
                
            except Exception as e:
                self.root.after(0, lambda: self.status_label.config(
                    text=f"❌ Error: {str(e)}", fg='#f44336'
                ))
        
        threading.Thread(target=init_thread, daemon=True).start()
    
    def get_recommendations(self):
        """Get recommendations for selected movie"""
        if not self.is_system_ready:
            messagebox.showwarning("System Not Ready", "Please wait for initialization.")
            return
        
        movie = self.movie_var.get()
        method = self.method_var.get()
        num_recs = self.num_recs_var.get()
        
        if not movie:
            messagebox.showwarning("No Selection", "Please select a movie.")
            return
        
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "🔄 Generating recommendations...\n")
        self.root.update()
        
        try:
            # Get recommendations
            if method == "content":
                recs = self.recommender.get_content_based_recommendations(movie, num_recs)
                method_name = "Content-Based Filtering"
            elif method == "collaborative":
                recs = self.recommender.get_collaborative_recommendations(movie, num_recs)
                method_name = "Collaborative Filtering"
            else:
                recs = self.recommender.get_hybrid_recommendations(movie, num_recs)
                method_name = "Hybrid Approach"
            
            # Display results
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"🎬 Selected: {movie}\n")
            self.results_text.insert(tk.END, f"🔍 Method: {method_name}\n")
            self.results_text.insert(tk.END, "="*60 + "\n\n")
            
            if isinstance(recs, list):
                self.results_text.insert(tk.END, f"🎯 Top {len(recs)} Recommendations:\n\n")
                for i, rec in enumerate(recs, 1):
                    self.results_text.insert(tk.END, f"{i:2d}. {rec}\n")
                    
                    # Add genre info
                    try:
                        movie_row, _ = self.recommender._find_movie(rec)
                        if movie_row is not None:
                            genres = movie_row['genres']
                            self.results_text.insert(tk.END, f"     Genres: {genres}\n\n")
                    except:
                        self.results_text.insert(tk.END, "\n")
            else:
                self.results_text.insert(tk.END, f"❌ {recs}\n")
                
        except Exception as e:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"❌ Error: {str(e)}")
    
    def compare_methods(self):
        """Compare all recommendation methods"""
        if not self.is_system_ready:
            return
        
        movie = self.comp_movie_var.get()
        if not movie:
            return
        
        self.comp_results.delete(1.0, tk.END)
        self.comp_results.insert(tk.END, "🔄 Comparing methods...\n")
        self.root.update()
        
        try:
            methods = [
                ("Content-Based", self.recommender.get_content_based_recommendations),
                ("Collaborative", self.recommender.get_collaborative_recommendations),
                ("Hybrid", self.recommender.get_hybrid_recommendations)
            ]
            
            self.comp_results.delete(1.0, tk.END)
            self.comp_results.insert(tk.END, f"🎬 Comparing methods for: {movie}\n")
            self.comp_results.insert(tk.END, "="*70 + "\n\n")
            
            for method_name, method_func in methods:
                self.comp_results.insert(tk.END, f"📋 {method_name} Recommendations:\n")
                
                try:
                    recs = method_func(movie, 5)
                    if isinstance(recs, list):
                        for i, rec in enumerate(recs, 1):
                            self.comp_results.insert(tk.END, f"  {i}. {rec}\n")
                    else:
                        self.comp_results.insert(tk.END, f"  ❌ {recs}\n")
                except Exception as e:
                    self.comp_results.insert(tk.END, f"  ❌ Error: {str(e)}\n")
                
                self.comp_results.insert(tk.END, "\n" + "-"*50 + "\n\n")
                
        except Exception as e:
            self.comp_results.delete(1.0, tk.END)
            self.comp_results.insert(tk.END, f"❌ Error: {str(e)}")
    
    def create_analytics(self):
        """Create analytics visualizations"""
        try:
            # Clear existing content
            for widget in self.analytics_content.winfo_children():
                widget.destroy()
            
            # Create matplotlib figure
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
            fig.patch.set_facecolor('#2d2d2d')
            
            # Genre distribution
            genres_data = []
            for genres_str in self.recommender.movies_df['genres']:
                genres_data.extend(genres_str.split('|'))
            
            from collections import Counter
            genre_counts = Counter(genres_data)
            top_genres = dict(genre_counts.most_common(8))
            
            ax1.bar(range(len(top_genres)), list(top_genres.values()), color='#4CAF50')
            ax1.set_title('Top Movie Genres', color='white', fontsize=12)
            ax1.set_xticks(range(len(top_genres)))
            ax1.set_xticklabels(list(top_genres.keys()), rotation=45, ha='right', color='white')
            ax1.tick_params(colors='white')
            ax1.set_facecolor('#3d3d3d')
            
            # Rating distribution
            ratings = self.recommender.ratings_df['rating'].values
            ax2.hist(ratings, bins=10, color='#2196F3', alpha=0.7)
            ax2.set_title('Rating Distribution', color='white', fontsize=12)
            ax2.set_xlabel('Rating', color='white')
            ax2.set_ylabel('Frequency', color='white')
            ax2.tick_params(colors='white')
            ax2.set_facecolor('#3d3d3d')
            
            # Movies per user
            user_counts = self.recommender.ratings_df['userId'].value_counts()
            ax3.bar(range(len(user_counts)), user_counts.values, color='#FF9800')
            ax3.set_title('Movies Rated per User', color='white', fontsize=12)
            ax3.set_xlabel('User ID', color='white')
            ax3.set_ylabel('Number of Ratings', color='white')
            ax3.tick_params(colors='white')
            ax3.set_facecolor('#3d3d3d')
            
            # Average rating per movie
            movie_avg_ratings = self.recommender.ratings_df.groupby('movieId')['rating'].mean()
            ax4.hist(movie_avg_ratings.values, bins=10, color='#9C27B0', alpha=0.7)
            ax4.set_title('Average Rating per Movie', color='white', fontsize=12)
            ax4.set_xlabel('Average Rating', color='white')
            ax4.set_ylabel('Number of Movies', color='white')
            ax4.tick_params(colors='white')
            ax4.set_facecolor('#3d3d3d')
            
            plt.tight_layout()
            
            # Embed in tkinter
            canvas = FigureCanvasTkAgg(fig, self.analytics_content)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)
            
        except Exception as e:
            error_label = tk.Label(
                self.analytics_content,
                text=f"Analytics unavailable: {str(e)}",
                fg='#f44336',
                bg='#2d2d2d',
                font=('Arial', 12)
            )
            error_label.pack(pady=50)


def main():
    """Main function"""
    root = tk.Tk()
    app = AdvancedMovieRecommenderGUI(root)
    
    # Center window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()


if __name__ == "__main__":
    main()