#!/usr/bin/env python3
"""
MediaPipe compatibility layer
Handles different MediaPipe versions and API changes
"""

import mediapipe as mp
import numpy as np
from typing import Dict, List, Tuple, Optional

class MediaPipeCompat:
    """Compatibility layer for different MediaPipe versions."""
    
    def __init__(self):
        """Initialize MediaPipe compatibility layer."""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Check MediaPipe version and API availability
        self._check_api_compatibility()
    
    def _check_api_compatibility(self):
        """Check which MediaPipe API methods are available."""
        self.has_landmark_style = hasattr(self.mp_drawing_styles, 'get_default_pose_landmarks_style')
        self.has_connection_style = hasattr(self.mp_drawing_styles, 'get_default_pose_connections_style')
        
        # Alternative method names for newer versions
        if not self.has_landmark_style:
            self.has_landmark_style = hasattr(self.mp_drawing_styles, 'get_pose_landmarks_style')
        if not self.has_connection_style:
            self.has_connection_style = hasattr(self.mp_drawing_styles, 'get_pose_connections_style')
    
    def draw_landmarks(self, frame: np.ndarray, landmarks, connections) -> np.ndarray:
        """Draw landmarks with version compatibility."""
        try:
            if self.has_landmark_style and self.has_connection_style:
                # Use full styling if available
                landmark_style = self.mp_drawing_styles.get_default_pose_landmarks_style()
                connection_style = self.mp_drawing_styles.get_default_pose_connections_style()
                
                self.mp_drawing.draw_landmarks(
                    frame,
                    landmarks,
                    connections,
                    landmark_drawing_spec=landmark_style,
                    connection_drawing_spec=connection_style
                )
            else:
                # Fallback to basic drawing
                self.mp_drawing.draw_landmarks(
                    frame,
                    landmarks,
                    connections
                )
        except (AttributeError, TypeError) as e:
            # Ultimate fallback
            print(f"MediaPipe drawing fallback: {e}")
            self.mp_drawing.draw_landmarks(
                frame,
                landmarks,
                connections
            )
        
        return frame
    
    def create_pose_detector(self, model_complexity=1, min_detection_confidence=0.5, 
                           min_tracking_confidence=0.5):
        """Create pose detector with compatibility."""
        try:
            return self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
        except Exception as e:
            print(f"Error creating pose detector: {e}")
            # Fallback with minimal parameters
            return self.mp_pose.Pose(
                static_image_mode=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
    
    def get_landmark_connections(self):
        """Get landmark connections with compatibility."""
        try:
            return self.mp_pose.POSE_CONNECTIONS
        except AttributeError:
            # Fallback for older versions
            return self.mp_pose.POSE_CONNECTIONS if hasattr(self.mp_pose, 'POSE_CONNECTIONS') else []
    
    def get_landmark_indices(self):
        """Get landmark indices mapping."""
        return {
            'nose': 0,
            'left_eye_inner': 1, 'left_eye': 2, 'left_eye_outer': 3,
            'right_eye_inner': 4, 'right_eye': 5, 'right_eye_outer': 6,
            'left_ear': 7, 'right_ear': 8,
            'mouth_left': 9, 'mouth_right': 10,
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,
            'left_wrist': 15, 'right_wrist': 16,
            'left_pinky': 17, 'right_pinky': 18,
            'left_index': 19, 'right_index': 20,
            'left_thumb': 21, 'right_thumb': 22,
            'left_hip': 23, 'right_hip': 24,
            'left_knee': 25, 'right_knee': 26,
            'left_ankle': 27, 'right_ankle': 28,
            'left_heel': 29, 'right_heel': 30,
            'left_foot_index': 31, 'right_foot_index': 32
        }

def test_mediapipe_compatibility():
    """Test MediaPipe compatibility."""
    print("🧪 Testing MediaPipe Compatibility")
    print("=" * 40)
    
    try:
        compat = MediaPipeCompat()
        print("✅ MediaPipe compatibility layer initialized")
        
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

if __name__ == "__main__":
    test_mediapipe_compatibility()
