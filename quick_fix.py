#!/usr/bin/env python3
"""
Quick fix script for installation issues
"""

import subprocess
import sys
import os

def main():
    """Quick fix for common installation issues."""
    print("🔧 Quick Fix for Pose Analysis Studio")
    print("=" * 40)
    
    # Step 1: Upgrade pip
    print("1. Upgrading pip...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=True)
        print("✅ Pip upgraded")
    except:
        print("⚠️ Pip upgrade failed, continuing...")
    
    # Step 2: Install packages one by one
    print("\n2. Installing packages individually...")
    
    packages = [
        "numpy",
        "opencv-python", 
        "matplotlib",
        "pandas",
        "PyQt5",
        "mediapipe"
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], check=True)
            print(f"✅ {package} installed")
        except subprocess.CalledProcessError:
            print(f"❌ {package} failed, trying with --no-cache-dir...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", package], check=True)
                print(f"✅ {package} installed with --no-cache-dir")
            except subprocess.CalledProcessError:
                print(f"❌ {package} installation failed completely")
    
    # Step 3: Test installation
    print("\n3. Testing installation...")
    try:
        import numpy
        import cv2
        import matplotlib
        import pandas
        import PyQt5
        import mediapipe
        print("✅ All packages imported successfully!")
        print("\n🎉 Quick fix completed! You can now run:")
        print("   python run_qt5_app.py")
    except ImportError as e:
        print(f"❌ Import test failed: {e}")
        print("\nPlease try the full setup script:")
        print("   python setup_environment.py")
        print("\nOr check the troubleshooting guide:")
        print("   TROUBLESHOOTING.md")

if __name__ == "__main__":
    main()
