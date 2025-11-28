#!/usr/bin/env python3
"""
Comprehensive Launcher for Pose Analysis Applications
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import PyQt5
        import cv2
        import mediapipe
        import numpy
        import matplotlib
        import pandas
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return False

def install_dependencies():
    """Install required dependencies."""
    print("Installing dependencies...")
    try:
        # Try the setup script first
        if os.path.exists("setup_environment.py"):
            print("Using setup_environment.py for installation...")
            subprocess.check_call([sys.executable, "setup_environment.py"])
            return True
        else:
            # Fallback to simple requirements
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements_simple.txt"])
            return True
    except subprocess.CalledProcessError as e:
        print(f"Installation failed: {e}")
        print("Please try running: python setup_environment.py")
        return False

def run_basic_qt5():
    """Run the basic Qt5 application."""
    try:
        subprocess.run([sys.executable, "qt5_pose_analyzer.py"])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def run_advanced_qt5():
    """Run the advanced Qt5 application."""
    try:
        subprocess.run([sys.executable, "qt5_advanced_analyzer.py"])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def run_streamlit_basic():
    """Run the basic Streamlit application."""
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "pose_analysis_ui.py",
            "--server.port", "8501", "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def run_streamlit_advanced():
    """Run the advanced Streamlit application."""
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "advanced_pose_ui.py",
            "--server.port", "8502", "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running application: {e}")

def main():
    """Main launcher function."""
    print("🤸 Pose Analysis Studio - Comprehensive Launcher")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        print("Installing missing dependencies...")
        if not install_dependencies():
            print("❌ Failed to install dependencies")
            return
        print("✅ Dependencies installed successfully")
    
    print("\nChoose your preferred interface:")
    print("=" * 40)
    print("🖥️  DESKTOP APPLICATIONS (Qt5)")
    print("1. 🎬 Basic Qt5 App - Simple desktop interface")
    print("2. 🏃 Advanced Qt5 App - Desktop with real-time plotting")
    print("")
    print("🌐 WEB APPLICATIONS (Streamlit)")
    print("3. 🎬 Basic Web App - Simple browser interface")
    print("4. 🏃 Advanced Web App - Browser with analytics")
    print("")
    print("🚀 BATCH OPTIONS")
    print("5. 🖥️ Run both Qt5 apps")
    print("6. 🌐 Run both web apps")
    print("7. 🚀 Run all applications")
    
    choice = input("\nEnter your choice (1-7): ").strip()
    
    if choice == "1":
        print("\n🚀 Starting Basic Qt5 Pose Analysis Studio...")
        print("Desktop application will open shortly")
        print("=" * 50)
        run_basic_qt5()
    
    elif choice == "2":
        print("\n🚀 Starting Advanced Qt5 Pose Analysis Studio...")
        print("Desktop application with real-time plotting will open shortly")
        print("=" * 50)
        run_advanced_qt5()
    
    elif choice == "3":
        print("\n🚀 Starting Basic Web Pose Analysis Studio...")
        print("Web application will open at http://localhost:8501")
        print("=" * 50)
        run_streamlit_basic()
    
    elif choice == "4":
        print("\n🚀 Starting Advanced Web Pose Analysis Studio...")
        print("Web application will open at http://localhost:8502")
        print("=" * 50)
        run_streamlit_advanced()
    
    elif choice == "5":
        print("\n🚀 Starting both Qt5 applications...")
        print("Both desktop applications will open")
        print("=" * 50)
        
        import threading
        
        def run_basic():
            run_basic_qt5()
        
        def run_advanced():
            run_advanced_qt5()
        
        t1 = threading.Thread(target=run_basic)
        t2 = threading.Thread(target=run_advanced)
        
        t1.start()
        t2.start()
        
        try:
            t1.join()
            t2.join()
        except KeyboardInterrupt:
            print("\nStopping applications...")
    
    elif choice == "6":
        print("\n🚀 Starting both web applications...")
        print("Basic UI: http://localhost:8501")
        print("Advanced UI: http://localhost:8502")
        print("=" * 50)
        
        import threading
        
        def run_basic():
            run_streamlit_basic()
        
        def run_advanced():
            run_streamlit_advanced()
        
        t1 = threading.Thread(target=run_basic)
        t2 = threading.Thread(target=run_advanced)
        
        t1.start()
        t2.start()
        
        try:
            t1.join()
            t2.join()
        except KeyboardInterrupt:
            print("\nStopping applications...")
    
    elif choice == "7":
        print("\n🚀 Starting all applications...")
        print("Basic Qt5: Desktop app")
        print("Advanced Qt5: Desktop app with plotting")
        print("Basic Web: http://localhost:8501")
        print("Advanced Web: http://localhost:8502")
        print("=" * 50)
        
        import threading
        
        def run_basic_qt():
            run_basic_qt5()
        
        def run_advanced_qt():
            run_advanced_qt5()
        
        def run_basic_web():
            run_streamlit_basic()
        
        def run_advanced_web():
            run_streamlit_advanced()
        
        t1 = threading.Thread(target=run_basic_qt)
        t2 = threading.Thread(target=run_advanced_qt)
        t3 = threading.Thread(target=run_basic_web)
        t4 = threading.Thread(target=run_advanced_web)
        
        t1.start()
        t2.start()
        t3.start()
        t4.start()
        
        try:
            t1.join()
            t2.join()
            t3.join()
            t4.join()
        except KeyboardInterrupt:
            print("\nStopping all applications...")
    
    else:
        print("❌ Invalid choice. Please run the script again and choose 1-7.")

if __name__ == "__main__":
    main()
