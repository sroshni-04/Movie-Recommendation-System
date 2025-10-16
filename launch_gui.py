"""
Simple launcher for the Movie Recommendation System GUI
Choose between basic and advanced GUI versions
"""

import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

def launch_basic_gui():
    """Launch the basic GUI version"""
    try:
        subprocess.Popen([sys.executable, "movie_recommender_gui.py"])
        root.destroy()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to launch basic GUI: {str(e)}")

def launch_advanced_gui():
    """Launch the advanced GUI version"""
    try:
        subprocess.Popen([sys.executable, "advanced_gui.py"])
        root.destroy()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to launch advanced GUI: {str(e)}")

def launch_console():
    """Launch the console version"""
    try:
        subprocess.Popen([sys.executable, "interactive_example.py"])
        root.destroy()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to launch console version: {str(e)}")

# Create launcher window
root = tk.Tk()
root.title("🎬 Movie Recommendation System - Launcher")
root.geometry("500x400")
root.configure(bg='#2c3e50')

# Title
title_label = tk.Label(
    root,
    text="🎬 Movie Recommendation System",
    font=('Arial', 18, 'bold'),
    fg='#ecf0f1',
    bg='#2c3e50'
)
title_label.pack(pady=30)

subtitle_label = tk.Label(
    root,
    text="Choose your preferred interface:",
    font=('Arial', 12),
    fg='#bdc3c7',
    bg='#2c3e50'
)
subtitle_label.pack(pady=10)

# Button frame
button_frame = tk.Frame(root, bg='#2c3e50')
button_frame.pack(pady=40)

# Basic GUI button
basic_button = tk.Button(
    button_frame,
    text="🖥️ Basic GUI\n(Simple & Clean)",
    command=launch_basic_gui,
    font=('Arial', 12, 'bold'),
    bg='#3498db',
    fg='white',
    relief='raised',
    bd=3,
    padx=20,
    pady=15,
    width=20,
    height=3
)
basic_button.pack(pady=10)

# Advanced GUI button
advanced_button = tk.Button(
    button_frame,
    text="🚀 Advanced GUI\n(Full Features + Analytics)",
    command=launch_advanced_gui,
    font=('Arial', 12, 'bold'),
    bg='#e74c3c',
    fg='white',
    relief='raised',
    bd=3,
    padx=20,
    pady=15,
    width=20,
    height=3
)
advanced_button.pack(pady=10)

# Console button
console_button = tk.Button(
    button_frame,
    text="💻 Console Interface\n(Text-Based)",
    command=launch_console,
    font=('Arial', 12, 'bold'),
    bg='#27ae60',
    fg='white',
    relief='raised',
    bd=3,
    padx=20,
    pady=15,
    width=20,
    height=3
)
console_button.pack(pady=10)

# Info label
info_label = tk.Label(
    root,
    text="💡 Tip: Try the Advanced GUI for the best experience!",
    font=('Arial', 10),
    fg='#95a5a6',
    bg='#2c3e50'
)
info_label.pack(pady=20)

# Center the window
root.update_idletasks()
x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
root.geometry(f"+{x}+{y}")

root.mainloop()