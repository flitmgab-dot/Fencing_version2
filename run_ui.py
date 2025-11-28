#!/usr/bin/env python3
"""
Launcher script for the Pose Analysis UI
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import streamlit
        import cv2
        import mediapipe
        import numpy
        import pandas
        import plotly
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return False

def install_dependencies():
    """Install required dependencies."""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        return True
    except subprocess.CalledProcessError:
        return False

def run_basic_ui():
    """Run the basic pose analysis UI."""
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "pose_analysis_ui.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def run_advanced_ui():
    """Run the advanced pose analysis UI."""
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "advanced_pose_ui.py",
            "--server.port", "8502",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def main():
    """Main launcher function."""
    print("🤸 Pose Analysis Studio Launcher")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("Installing missing dependencies...")
        if not install_dependencies():
            print("❌ Failed to install dependencies")
            return
        print("✅ Dependencies installed successfully")
    
    print("\nChoose your analysis interface:")
    print("1. 🎬 Basic Pose Analysis - Simple frame-by-frame analysis")
    print("2. 🏃 Advanced Pose Analysis - Full video analytics with charts")
    print("3. 🚀 Run both (different ports)")
    
    choice = input("\nEnter your choice (1, 2, or 3): ").strip()
    
    if choice == "1":
        print("\n🚀 Starting Basic Pose Analysis Studio...")
        print("The application will open in your web browser at http://localhost:8501")
        print("Press Ctrl+C to stop the application")
        print("=" * 50)
        run_basic_ui()
    
    elif choice == "2":
        print("\n🚀 Starting Advanced Pose Analysis Studio...")
        print("The application will open in your web browser at http://localhost:8502")
        print("Press Ctrl+C to stop the application")
        print("=" * 50)
        run_advanced_ui()
    
    elif choice == "3":
        print("\n🚀 Starting both applications...")
        print("Basic UI: http://localhost:8501")
        print("Advanced UI: http://localhost:8502")
        print("Press Ctrl+C to stop both applications")
        print("=" * 50)
        
        # Run both in separate processes
        import threading
        
        def run_basic():
            run_basic_ui()
        
        def run_advanced():
            run_advanced_ui()
        
        t1 = threading.Thread(target=run_basic)
        t2 = threading.Thread(target=run_advanced)
        
        t1.start()
        t2.start()
        
        try:
            t1.join()
            t2.join()
        except KeyboardInterrupt:
            print("\nStopping applications...")
    
    else:
        print("❌ Invalid choice. Please run the script again and choose 1, 2, or 3.")

if __name__ == "__main__":
    main()
