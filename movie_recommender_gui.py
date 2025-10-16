"""
Movie Recommendation System - GUI Version
A graphical user interface for the movie recommendation system using tkinter
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
from movie_recommender import MovieRecommendationSystem

class MovieRecommenderGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎬 Movie Recommendation System")
        self.root.geometry("900x700")
        self.root.configure(bg='#2c3e50')
        
        # Initialize the recommendation system
        self.recommender = None
        self.is_system_ready = False
        
        # Create the GUI
        self.create_widgets()
        
        # Initialize the system in background
        self.initialize_system()
    
    def create_widgets(self):
        """Create and layout all GUI widgets"""
        
        # Main title
        title_frame = tk.Frame(self.root, bg='#2c3e50')
        title_frame.pack(pady=20)
        
        title_label = tk.Label(
            title_frame, 
            text="🎬 Movie Recommendation System",
            font=('Arial', 24, 'bold'),
            fg='#ecf0f1',
            bg='#2c3e50'
        )
        title_label.pack()
        
        subtitle_label = tk.Label(
            title_frame,
            text="Discover movies you'll love using AI-powered recommendations",
            font=('Arial', 12),
            fg='#bdc3c7',
            bg='#2c3e50'
        )
        subtitle_label.pack(pady=(5, 0))
        
        # Status frame
        self.status_frame = tk.Frame(self.root, bg='#2c3e50')
        self.status_frame.pack(pady=10)
        
        self.status_label = tk.Label(
            self.status_frame,
            text="🔄 Initializing recommendation system...",
            font=('Arial', 11),
            fg='#f39c12',
            bg='#2c3e50'
        )
        self.status_label.pack()
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#34495e', relief='raised', bd=2)
        main_frame.pack(padx=20, pady=10, fill='both', expand=True)
        
        # Input section
        input_frame = tk.Frame(main_frame, bg='#34495e')
        input_frame.pack(pady=20, padx=20, fill='x')
        
        # Movie selection
        movie_label = tk.Label(
            input_frame,
            text="Select a movie you like:",
            font=('Arial', 14, 'bold'),
            fg='#ecf0f1',
            bg='#34495e'
        )
        movie_label.pack(anchor='w')
        
        # Movie dropdown
        self.movie_var = tk.StringVar()
        self.movie_dropdown = ttk.Combobox(
            input_frame,
            textvariable=self.movie_var,
            font=('Arial', 12),
            state='readonly',
            width=50
        )
        self.movie_dropdown.pack(pady=(5, 10), fill='x')
        
        # Recommendation method selection
        method_label = tk.Label(
            input_frame,
            text="Choose recommendation method:",
            font=('Arial', 14, 'bold'),
            fg='#ecf0f1',
            bg='#34495e'
        )
        method_label.pack(anchor='w', pady=(10, 5))
        
        # Method radio buttons
        self.method_var = tk.StringVar(value="hybrid")
        
        method_frame = tk.Frame(input_frame, bg='#34495e')
        method_frame.pack(fill='x', pady=5)
        
        methods = [
            ("🔄 Hybrid (Best)", "hybrid"),
            ("📋 Content-Based", "content"),
            ("👥 Collaborative", "collaborative")
        ]
        
        for text, value in methods:
            rb = tk.Radiobutton(
                method_frame,
                text=text,
                variable=self.method_var,
                value=value,
                font=('Arial', 11),
                fg='#ecf0f1',
                bg='#34495e',
                selectcolor='#3498db',
                activebackground='#34495e',
                activeforeground='#ecf0f1'
            )
            rb.pack(side='left', padx=10)
        
        # Get recommendations button
        self.recommend_button = tk.Button(
            input_frame,
            text="🎯 Get Recommendations",
            command=self.get_recommendations,
            font=('Arial', 14, 'bold'),
            bg='#3498db',
            fg='white',
            relief='raised',
            bd=3,
            padx=20,
            pady=10,
            state='disabled'
        )
        self.recommend_button.pack(pady=20)
        
        # Results section
        results_frame = tk.Frame(main_frame, bg='#34495e')
        results_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        results_label = tk.Label(
            results_frame,
            text="📋 Recommendations:",
            font=('Arial', 14, 'bold'),
            fg='#ecf0f1',
            bg='#34495e'
        )
        results_label.pack(anchor='w')
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            font=('Arial', 11),
            bg='#ecf0f1',
            fg='#2c3e50',
            relief='sunken',
            bd=2,
            wrap='word',
            height=15
        )
        self.results_text.pack(pady=(5, 0), fill='both', expand=True)
        
        # Footer
        footer_frame = tk.Frame(self.root, bg='#2c3e50')
        footer_frame.pack(pady=10)
        
        footer_label = tk.Label(
            footer_frame,
            text="Powered by Machine Learning • Content-Based & Collaborative Filtering",
            font=('Arial', 10),
            fg='#95a5a6',
            bg='#2c3e50'
        )
        footer_label.pack()
    
    def initialize_system(self):
        """Initialize the recommendation system in a separate thread"""
        def init_thread():
            try:
                self.recommender = MovieRecommendationSystem()
                
                # Update status
                self.root.after(0, lambda: self.status_label.config(
                    text="📚 Loading movie data...", fg='#f39c12'
                ))
                
                self.recommender.load_sample_data()
                
                self.root.after(0, lambda: self.status_label.config(
                    text="⚙️ Preprocessing data...", fg='#f39c12'
                ))
                
                self.recommender.preprocess_data()
                
                self.root.after(0, lambda: self.status_label.config(
                    text="🧠 Building AI models...", fg='#f39c12'
                ))
                
                self.recommender.build_content_based_model()
                self.recommender.build_collaborative_filtering_model()
                
                # Populate movie dropdown
                movies = self.recommender.movies_df['title'].tolist()
                self.root.after(0, lambda: self.movie_dropdown.config(values=movies))
                self.root.after(0, lambda: self.movie_var.set(movies[0]))
                
                # Enable the button and update status
                self.is_system_ready = True
                self.root.after(0, lambda: self.recommend_button.config(state='normal'))
                self.root.after(0, lambda: self.status_label.config(
                    text="✅ System ready! Select a movie and get recommendations.", 
                    fg='#27ae60'
                ))
                
            except Exception as e:
                self.root.after(0, lambda: self.status_label.config(
                    text=f"❌ Error: {str(e)}", fg='#e74c3c'
                ))
                self.root.after(0, lambda: messagebox.showerror(
                    "Initialization Error", 
                    f"Failed to initialize the system:\n{str(e)}"
                ))
        
        # Start initialization in background
        init_thread = threading.Thread(target=init_thread, daemon=True)
        init_thread.start()
    
    def get_recommendations(self):
        """Get and display movie recommendations"""
        if not self.is_system_ready:
            messagebox.showwarning("System Not Ready", "Please wait for the system to initialize.")
            return
        
        selected_movie = self.movie_var.get()
        if not selected_movie:
            messagebox.showwarning("No Movie Selected", "Please select a movie first.")
            return
        
        method = self.method_var.get()
        
        # Clear previous results
        self.results_text.delete(1.0, tk.END)
        
        # Show loading message
        self.results_text.insert(tk.END, "🔄 Generating recommendations...\n\n")
        self.root.update()
        
        try:
            # Get movie information
            movie_info = self.get_movie_info(selected_movie)
            
            # Get recommendations based on selected method
            if method == "content":
                recommendations = self.recommender.get_content_based_recommendations(selected_movie, 5)
                method_name = "Content-Based Filtering"
                method_desc = "Based on movie genres and features"
            elif method == "collaborative":
                recommendations = self.recommender.get_collaborative_recommendations(selected_movie, 5)
                method_name = "Collaborative Filtering"
                method_desc = "Based on user rating patterns"
            else:  # hybrid
                recommendations = self.recommender.get_hybrid_recommendations(selected_movie, 5)
                method_name = "Hybrid Approach"
                method_desc = "Combining content-based and collaborative filtering"
            
            # Clear loading message and display results
            self.results_text.delete(1.0, tk.END)
            
            # Display selected movie info
            self.results_text.insert(tk.END, f"🎬 Selected Movie: {selected_movie}\n")
            self.results_text.insert(tk.END, f"{movie_info}\n")
            self.results_text.insert(tk.END, "="*60 + "\n\n")
            
            # Display method info
            self.results_text.insert(tk.END, f"🔍 Method: {method_name}\n")
            self.results_text.insert(tk.END, f"📝 Description: {method_desc}\n\n")
            
            # Display recommendations
            if isinstance(recommendations, list) and recommendations:
                self.results_text.insert(tk.END, "🎯 Recommended Movies:\n\n")
                for i, movie in enumerate(recommendations, 1):
                    self.results_text.insert(tk.END, f"  {i}. {movie}\n")
                    
                    # Add movie details if available
                    try:
                        movie_details = self.get_movie_info(movie, brief=True)
                        self.results_text.insert(tk.END, f"     {movie_details}\n\n")
                    except:
                        self.results_text.insert(tk.END, "\n")
            else:
                self.results_text.insert(tk.END, f"❌ {recommendations}\n")
            
            # Add comparison note for hybrid method
            if method == "hybrid":
                self.results_text.insert(tk.END, "\n" + "="*60 + "\n")
                self.results_text.insert(tk.END, "💡 Tip: Try different methods to see how they compare!\n")
                self.results_text.insert(tk.END, "• Content-Based: Finds movies with similar genres\n")
                self.results_text.insert(tk.END, "• Collaborative: Finds movies liked by similar users\n")
                self.results_text.insert(tk.END, "• Hybrid: Combines both approaches for better results\n")
                
        except Exception as e:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"❌ Error generating recommendations:\n{str(e)}")
            messagebox.showerror("Recommendation Error", f"Failed to generate recommendations:\n{str(e)}")
    
    def get_movie_info(self, movie_title, brief=False):
        """Get formatted movie information"""
        try:
            movie_info = self.recommender.movies_df[
                self.recommender.movies_df['title'].str.contains(movie_title, case=False, na=False)
            ]
            
            if movie_info.empty:
                return "Movie information not available"
            
            movie = movie_info.iloc[0]
            
            if brief:
                return f"Genres: {movie['genres']}"
            else:
                info = f"Genres: {movie['genres']}\n"
                
                # Add rating info if available
                movie_ratings = self.recommender.ratings_df[
                    self.recommender.ratings_df['movieId'] == movie['movieId']
                ]
                if not movie_ratings.empty:
                    avg_rating = movie_ratings['rating'].mean()
                    num_ratings = len(movie_ratings)
                    info += f"Average Rating: {avg_rating:.2f}/5.0 ({num_ratings} ratings)"
                else:
                    info += "No ratings available"
                
                return info
                
        except Exception as e:
            return f"Error getting movie info: {str(e)}"


def main():
    """Main function to run the GUI application"""
    root = tk.Tk()
    
    # Set window icon (if available)
    try:
        root.iconbitmap('movie_icon.ico')  # Optional: add an icon file
    except:
        pass
    
    # Create the application
    app = MovieRecommenderGUI(root)
    
    # Center the window on screen
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    # Start the GUI event loop
    root.mainloop()


if __name__ == "__main__":
    main()