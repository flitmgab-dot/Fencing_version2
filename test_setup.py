#!/usr/bin/env python3
"""
Test script to verify the fencing pose analysis setup
"""

import os
import sys

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing package imports...")
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError:
        print("❌ OpenCV import failed")
        return False
    
    try:
        import mediapipe as mp
        print("✅ MediaPipe imported successfully")
    except ImportError:
        print("❌ MediaPipe import failed")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError:
        print("❌ NumPy import failed")
        return False
    
    return True

def test_video_file():
    """Test if the video file exists and is readable."""
    print("\nTesting video file...")
    
    video_path = "data/Fencing1.mp4"
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Cannot open video file")
            return False
        
        # Get basic video info
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"✅ Video file is readable")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Frames: {frame_count}")
        
        cap.release()
        return True
        
    except Exception as e:
        print(f"❌ Error reading video: {e}")
        return False

def test_mediapipe_pose():
    """Test MediaPipe pose detection initialization."""
    print("\nTesting MediaPipe pose detection...")
    
    try:
        import mediapipe as mp
        
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        print("✅ MediaPipe pose detection initialized successfully")
        return True
        
    except Exception as e:
        print(f"❌ MediaPipe pose detection failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Fencing Pose Analysis - Setup Test")
    print("=" * 40)
    
    all_tests_passed = True
    
    # Test imports
    if not test_imports():
        all_tests_passed = False
    
    # Test video file
    if not test_video_file():
        all_tests_passed = False
    
    # Test MediaPipe
    if not test_mediapipe_pose():
        all_tests_passed = False
    
    print("\n" + "=" * 40)
    if all_tests_passed:
        print("✅ All tests passed! Ready to run pose analysis.")
        print("\nTo run the analysis:")
        print("  python fencing_pose_analysis.py")
        print("  or")
        print("  python install_and_run.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nTo fix issues:")
        print("  pip install -r requirements.txt")

if __name__ == "__main__":
    main()
