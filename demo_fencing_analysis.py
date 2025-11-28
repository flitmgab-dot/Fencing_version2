#!/usr/bin/env python3
"""
Demo script for Fencing Pose Analysis
Shows how to use the enhanced Qt5 applications with video upload and real-time skeleton analysis
"""

import sys
import os
from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtCore import QTimer

def demo_basic_application():
    """Demo the basic Qt5 application."""
    print("🎬 Starting Basic Fencing Pose Analysis Demo")
    print("=" * 50)
    print("Features:")
    print("✅ Video upload with drag & drop")
    print("✅ Real-time skeleton display")
    print("✅ Live angle measurements")
    print("✅ Frame-by-frame navigation")
    print("✅ Export capabilities")
    print("")
    print("Instructions:")
    print("1. Click '📁 Upload Video' to select a fencing video")
    print("2. Use playback controls to navigate")
    print("3. Enable 'Real-time Analysis' to see skeleton while playing")
    print("4. View angle measurements in the right panel")
    print("5. Export data when needed")
    print("")
    
    try:
        from qt5_pose_analyzer import PoseAnalysisMainWindow
        
        app = QApplication(sys.argv)
        window = PoseAnalysisMainWindow()
        window.show()
        
        # Show demo message
        QMessageBox.information(window, "Demo Mode", 
                               "Welcome to Fencing Pose Analysis!\n\n"
                               "1. Click 'Upload Video' to load a fencing video\n"
                               "2. Enable 'Real-time Analysis' checkbox\n"
                               "3. Click Play to see skeleton overlay\n"
                               "4. Watch angles update in real-time!")
        
        sys.exit(app.exec_())
        
    except ImportError as e:
        print(f"❌ Error importing basic application: {e}")
        print("Please run: python quick_fix.py")

def demo_advanced_application():
    """Demo the advanced Qt5 application."""
    print("🏃 Starting Advanced Fencing Pose Analysis Demo")
    print("=" * 50)
    print("Features:")
    print("✅ Video upload with drag & drop")
    print("✅ Real-time skeleton display")
    print("✅ Live angle measurements")
    print("✅ Real-time plotting")
    print("✅ Statistical analysis")
    print("✅ Data recording and export")
    print("")
    print("Instructions:")
    print("1. Click '📁 Upload Video' to select a fencing video")
    print("2. Enable 'Real-time Analysis' for skeleton overlay")
    print("3. Click 'Start Recording' to collect data")
    print("4. Watch real-time plots and statistics")
    print("5. Export comprehensive data")
    print("")
    
    try:
        from qt5_advanced_analyzer import AdvancedPoseAnalysisMainWindow
        
        app = QApplication(sys.argv)
        window = AdvancedPoseAnalysisMainWindow()
        window.show()
        
        # Show demo message
        QMessageBox.information(window, "Advanced Demo Mode", 
                               "Welcome to Advanced Fencing Pose Analysis!\n\n"
                               "1. Click 'Upload Video' to load a fencing video\n"
                               "2. Enable 'Real-time Analysis' checkbox\n"
                               "3. Click 'Start Recording' to collect data\n"
                               "4. Watch real-time plots in the 'Real-time Plot' tab\n"
                               "5. View statistics in the 'Statistics' tab\n"
                               "6. Export data when ready!")
        
        sys.exit(app.exec_())
        
    except ImportError as e:
        print(f"❌ Error importing advanced application: {e}")
        print("Please run: python quick_fix.py")

def show_feature_comparison():
    """Show comparison of features between applications."""
    print("📊 Feature Comparison")
    print("=" * 30)
    print("")
    print("🎬 BASIC APPLICATION:")
    print("  ✅ Video upload and playback")
    print("  ✅ Real-time skeleton display")
    print("  ✅ Live angle measurements")
    print("  ✅ Frame navigation")
    print("  ✅ Settings panel")
    print("  ✅ Data export (CSV/JSON)")
    print("")
    print("🏃 ADVANCED APPLICATION:")
    print("  ✅ All basic features")
    print("  ✅ Real-time plotting")
    print("  ✅ Statistical analysis")
    print("  ✅ Data recording")
    print("  ✅ Multi-tab interface")
    print("  ✅ Enhanced visualizations")
    print("  ✅ Comprehensive export")
    print("")

def main():
    """Main demo function."""
    print("🤸 Fencing Pose Analysis - Demo Mode")
    print("=" * 50)
    print("")
    print("Choose your demo:")
    print("1. 🎬 Basic Application Demo")
    print("2. 🏃 Advanced Application Demo")
    print("3. 📊 Feature Comparison")
    print("4. 🚀 Run Both Applications")
    print("")
    
    choice = input("Enter your choice (1-4): ").strip()
    
    if choice == "1":
        demo_basic_application()
    elif choice == "2":
        demo_advanced_application()
    elif choice == "3":
        show_feature_comparison()
    elif choice == "4":
        print("🚀 Starting both applications...")
        print("This will open both basic and advanced applications")
        print("You can compare features side by side!")
        
        import subprocess
        import threading
        
        def run_basic():
            subprocess.run([sys.executable, "qt5_pose_analyzer.py"])
        
        def run_advanced():
            subprocess.run([sys.executable, "qt5_advanced_analyzer.py"])
        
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
        print("❌ Invalid choice. Please run the script again and choose 1-4.")

if __name__ == "__main__":
    main()
