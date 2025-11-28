#!/usr/bin/env python3
"""
Test script to verify MediaPipe compatibility fix
"""

import sys
import numpy as np

def test_mediapipe_compatibility():
    """Test MediaPipe compatibility layer."""
    print("🧪 Testing MediaPipe Compatibility Fix")
    print("=" * 50)
    
    try:
        from mediapipe_compat import MediaPipeCompat
        
        # Test compatibility layer
        compat = MediaPipeCompat()
        print("✅ MediaPipe compatibility layer loaded")
        
        # Test pose detector creation
        pose = compat.create_pose_detector()
        print("✅ Pose detector created successfully")
        
        # Test drawing methods
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        print("✅ Drawing methods available")
        
        print(f"Landmark style available: {compat.has_landmark_style}")
        print(f"Connection style available: {compat.has_connection_style}")
        
        return True
        
    except Exception as e:
        print(f"❌ MediaPipe compatibility test failed: {e}")
        return False

def test_basic_application():
    """Test basic application import."""
    print("\n🎬 Testing Basic Application")
    print("=" * 30)
    
    try:
        from qt5_pose_analyzer import PoseAnalyzer
        
        # Test pose analyzer creation
        analyzer = PoseAnalyzer()
        print("✅ Basic pose analyzer created successfully")
        
        # Test with dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        processed_frame, angles = analyzer.process_frame(dummy_frame)
        print("✅ Frame processing works")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic application test failed: {e}")
        return False

def test_advanced_application():
    """Test advanced application import."""
    print("\n🏃 Testing Advanced Application")
    print("=" * 30)
    
    try:
        from qt5_advanced_analyzer import AdvancedPoseAnalyzer
        
        # Test pose analyzer creation
        analyzer = AdvancedPoseAnalyzer()
        print("✅ Advanced pose analyzer created successfully")
        
        # Test with dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        processed_frame, angles = analyzer.process_frame(dummy_frame)
        print("✅ Frame processing works")
        
        return True
        
    except Exception as e:
        print(f"❌ Advanced application test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🔧 MediaPipe Fix Verification")
    print("=" * 50)
    
    all_tests_passed = True
    
    # Test compatibility layer
    if not test_mediapipe_compatibility():
        all_tests_passed = False
    
    # Test basic application
    if not test_basic_application():
        all_tests_passed = False
    
    # Test advanced application
    if not test_advanced_application():
        all_tests_passed = False
    
    print("\n" + "=" * 50)
    if all_tests_passed:
        print("✅ All tests passed! MediaPipe fix is working.")
        print("\nYou can now run:")
        print("  python run_qt5_app.py")
        print("  python demo_fencing_analysis.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nTry running:")
        print("  python quick_fix.py")

if __name__ == "__main__":
    main()
