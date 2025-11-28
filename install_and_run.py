#!/usr/bin/env python3
"""
Installation and setup script for Fencing Pose Analysis
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def check_video_file():
    """Check if the fencing video exists."""
    video_path = "data/Fencing1.mp4"
    if os.path.exists(video_path):
        print(f"✅ Found video file: {video_path}")
        return True
    else:
        print(f"❌ Video file not found: {video_path}")
        return False

def run_analysis():
    """Run the fencing pose analysis."""
    print("\n" + "="*50)
    print("Starting Fencing Pose Analysis...")
    print("="*50)
    
    try:
        # Import and run the main analysis
        from fencing_pose_analysis import main
        main()
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed.")
    except Exception as e:
        print(f"❌ Error running analysis: {e}")

def main():
    """Main setup and run function."""
    print("Fencing Pose Analysis Setup")
    print("="*30)
    
    # Check video file
    if not check_video_file():
        return
    
    # Install requirements
    if not install_requirements():
        return
    
    # Run analysis
    run_analysis()

if __name__ == "__main__":
    main()
