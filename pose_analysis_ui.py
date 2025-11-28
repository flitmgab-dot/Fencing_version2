#!/usr/bin/env python3
"""
Interactive Pose Analysis UI using Streamlit
Upload videos and analyze poses with real-time angle measurements
"""

import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
from typing import Dict, List, Tuple, Optional
import math
from PIL import Image
import io

# Configure Streamlit page
st.set_page_config(
    page_title="Pose Analysis Studio",
    page_icon="🤸",
    layout="wide",
    initial_sidebar_state="expanded"
)

class PoseAnalyzer:
    """Main class for pose analysis with angle calculations."""
    
    def __init__(self):
        """Initialize MediaPipe pose detection."""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize pose detection
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Define landmark indices for angle calculations
        self.landmark_indices = {
            'left_ankle': 27,
            'left_knee': 25,
            'left_hip': 23,
            'left_shoulder': 11,
            'left_elbow': 13,
            'left_wrist': 15,
            'right_ankle': 28,
            'right_knee': 26,
            'right_hip': 24,
            'right_shoulder': 12,
            'right_elbow': 14,
            'right_wrist': 16,
            'nose': 0
        }
    
    def calculate_angle(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """Calculate angle between three points in degrees."""
        # Calculate vectors
        v1 = point1 - point2
        v2 = point3 - point2
        
        # Calculate angle using dot product
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Avoid numerical errors
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def get_landmark_coords(self, landmarks, landmark_id: int) -> Optional[np.ndarray]:
        """Get 3D coordinates of a specific landmark."""
        if landmark_id < len(landmarks.landmark):
            landmark = landmarks.landmark[landmark_id]
            return np.array([landmark.x, landmark.y, landmark.z])
        return None
    
    def calculate_all_angles(self, landmarks) -> Dict[str, float]:
        """Calculate all relevant angles for pose analysis."""
        angles = {}
        
        # Get landmark coordinates
        coords = {}
        for name, idx in self.landmark_indices.items():
            coords[name] = self.get_landmark_coords(landmarks, idx)
        
        # Calculate angles
        try:
            # Left leg angles
            if all(coords[k] is not None for k in ['left_hip', 'left_knee', 'left_ankle']):
                angles['left_knee'] = self.calculate_angle(
                    coords['left_hip'], coords['left_knee'], coords['left_ankle']
                )
            
            # Right leg angles
            if all(coords[k] is not None for k in ['right_hip', 'right_knee', 'right_ankle']):
                angles['right_knee'] = self.calculate_angle(
                    coords['right_hip'], coords['right_knee'], coords['right_ankle']
                )
            
            # Left arm angles
            if all(coords[k] is not None for k in ['left_shoulder', 'left_elbow', 'left_wrist']):
                angles['left_elbow'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_elbow'], coords['left_wrist']
                )
            
            # Right arm angles
            if all(coords[k] is not None for k in ['right_shoulder', 'right_elbow', 'right_wrist']):
                angles['right_elbow'] = self.calculate_angle(
                    coords['right_shoulder'], coords['right_elbow'], coords['right_wrist']
                )
            
            # Hip angles (using shoulders as reference)
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'left_knee']):
                angles['left_hip'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_hip'], coords['left_knee']
                )
            
            if all(coords[k] is not None for k in ['right_shoulder', 'right_hip', 'right_knee']):
                angles['right_hip'] = self.calculate_angle(
                    coords['right_shoulder'], coords['right_hip'], coords['right_knee']
                )
            
            # Shoulder angles (using nose as reference)
            if all(coords[k] is not None for k in ['nose', 'left_shoulder', 'left_elbow']):
                angles['left_shoulder'] = self.calculate_angle(
                    coords['nose'], coords['left_shoulder'], coords['left_elbow']
                )
            
            if all(coords[k] is not None for k in ['nose', 'right_shoulder', 'right_elbow']):
                angles['right_shoulder'] = self.calculate_angle(
                    coords['nose'], coords['right_shoulder'], coords['right_elbow']
                )
            
            # Ankle angles (using knee as reference)
            if all(coords[k] is not None for k in ['left_knee', 'left_ankle', 'left_hip']):
                # Calculate ankle angle relative to ground (simplified)
                angles['left_ankle'] = self.calculate_angle(
                    coords['left_knee'], coords['left_ankle'], coords['left_hip']
                )
            
            if all(coords[k] is not None for k in ['right_knee', 'right_ankle', 'right_hip']):
                angles['right_ankle'] = self.calculate_angle(
                    coords['right_knee'], coords['right_ankle'], coords['right_hip']
                )
            
        except Exception as e:
            st.error(f"Error calculating angles: {e}")
        
        return angles
    
    def draw_pose_with_angles(self, frame: np.ndarray, landmarks, angles: Dict[str, float]) -> np.ndarray:
        """Draw pose landmarks with angle annotations."""
        h, w, _ = frame.shape
        
        # Draw MediaPipe pose
        self.mp_drawing.draw_landmarks(
            frame,
            landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=self.mp_drawing_styles.get_default_pose_connections_style()
        )
        
        # Draw angle annotations
        for angle_name, angle_value in angles.items():
            if angle_value is not None:
                # Get landmark coordinates for angle annotation
                landmark_coords = self._get_angle_annotation_coords(landmarks, angle_name)
                if landmark_coords:
                    x, y = landmark_coords
                    # Draw angle text
                    cv2.putText(frame, f"{angle_name}: {angle_value:.1f}°", 
                              (int(x * w), int(y * h) - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return frame
    
    def _get_angle_annotation_coords(self, landmarks, angle_name: str) -> Optional[Tuple[float, float]]:
        """Get coordinates for angle annotation placement."""
        if angle_name in ['left_knee', 'right_knee']:
            knee_idx = self.landmark_indices[angle_name]
            if knee_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[knee_idx]
                return landmark.x, landmark.y - 0.1
        
        elif angle_name in ['left_elbow', 'right_elbow']:
            elbow_idx = self.landmark_indices[angle_name]
            if elbow_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[elbow_idx]
                return landmark.x, landmark.y - 0.1
        
        elif angle_name in ['left_hip', 'right_hip']:
            hip_idx = self.landmark_indices[angle_name]
            if hip_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[hip_idx]
                return landmark.x, landmark.y - 0.1
        
        elif angle_name in ['left_shoulder', 'right_shoulder']:
            shoulder_idx = self.landmark_indices[angle_name]
            if shoulder_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[shoulder_idx]
                return landmark.x, landmark.y - 0.1
        
        elif angle_name in ['left_ankle', 'right_ankle']:
            ankle_idx = self.landmark_indices[angle_name]
            if ankle_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[ankle_idx]
                return landmark.x, landmark.y + 0.1
        
        return None
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Process a single frame and return annotated frame with angles."""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.pose.process(rgb_frame)
        
        angles = {}
        if results.pose_landmarks:
            # Calculate angles
            angles = self.calculate_all_angles(results.pose_landmarks)
            
            # Draw pose with angles
            frame = self.draw_pose_with_angles(frame, results.pose_landmarks, angles)
        
        return frame, angles

def main():
    """Main Streamlit application."""
    st.title("🤸 Pose Analysis Studio")
    st.markdown("Upload a video and analyze poses with real-time angle measurements")
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = PoseAnalyzer()
    if 'video_file' not in st.session_state:
        st.session_state.video_file = None
    if 'frame_number' not in st.session_state:
        st.session_state.frame_number = 0
    
    # Sidebar controls
    with st.sidebar:
        st.header("📁 Video Upload")
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file to analyze poses"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                st.session_state.video_file = tmp_file.name
            
            st.success(f"Video uploaded: {uploaded_file.name}")
        
        st.header("🎛️ Controls")
        
        # Model settings
        st.subheader("Detection Settings")
        model_complexity = st.selectbox(
            "Model Complexity",
            [0, 1, 2],
            index=1,
            help="Higher complexity = more accurate but slower"
        )
        
        min_detection_confidence = st.slider(
            "Detection Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Minimum confidence for pose detection"
        )
        
        min_tracking_confidence = st.slider(
            "Tracking Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Minimum confidence for pose tracking"
        )
        
        # Update analyzer settings
        if st.session_state.analyzer:
            st.session_state.analyzer.pose = st.session_state.analyzer.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.session_state.video_file:
            # Video processing
            cap = cv2.VideoCapture(st.session_state.video_file)
            
            if cap.isOpened():
                # Get video properties
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                st.subheader("📹 Video Analysis")
                
                # Frame navigation
                col_frame1, col_frame2, col_frame3 = st.columns([1, 2, 1])
                
                with col_frame1:
                    if st.button("⏮️ Previous Frame"):
                        st.session_state.frame_number = max(0, st.session_state.frame_number - 1)
                
                with col_frame2:
                    frame_number = st.slider(
                        "Frame",
                        min_value=0,
                        max_value=total_frames - 1,
                        value=st.session_state.frame_number,
                        step=1
                    )
                    st.session_state.frame_number = frame_number
                
                with col_frame3:
                    if st.button("⏭️ Next Frame"):
                        st.session_state.frame_number = min(total_frames - 1, st.session_state.frame_number + 1)
                
                # Process current frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.frame_number)
                ret, frame = cap.read()
                
                if ret:
                    # Process frame
                    processed_frame, angles = st.session_state.analyzer.process_frame(frame)
                    
                    # Convert to RGB for display
                    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    
                    # Display frame
                    st.image(processed_frame_rgb, caption=f"Frame {st.session_state.frame_number}", use_column_width=True)
                    
                    # Video info
                    st.info(f"Total frames: {total_frames} | FPS: {fps:.1f} | Current: {st.session_state.frame_number}")
                
                cap.release()
            else:
                st.error("Could not open video file")
        else:
            st.info("👆 Please upload a video file to begin analysis")
    
    with col2:
        st.subheader("📊 Angle Measurements")
        
        if st.session_state.video_file and 'angles' in locals():
            if angles:
                # Display angles in organized sections
                st.markdown("### 🦵 Leg Angles")
                if 'left_knee' in angles:
                    st.metric("Left Knee", f"{angles['left_knee']:.1f}°")
                if 'right_knee' in angles:
                    st.metric("Right Knee", f"{angles['right_knee']:.1f}°")
                if 'left_ankle' in angles:
                    st.metric("Left Ankle", f"{angles['left_ankle']:.1f}°")
                if 'right_ankle' in angles:
                    st.metric("Right Ankle", f"{angles['right_ankle']:.1f}°")
                
                st.markdown("### 💪 Arm Angles")
                if 'left_elbow' in angles:
                    st.metric("Left Elbow", f"{angles['left_elbow']:.1f}°")
                if 'right_elbow' in angles:
                    st.metric("Right Elbow", f"{angles['right_elbow']:.1f}°")
                if 'left_shoulder' in angles:
                    st.metric("Left Shoulder", f"{angles['left_shoulder']:.1f}°")
                if 'right_shoulder' in angles:
                    st.metric("Right Shoulder", f"{angles['right_shoulder']:.1f}°")
                
                st.markdown("### 🏃 Hip Angles")
                if 'left_hip' in angles:
                    st.metric("Left Hip", f"{angles['left_hip']:.1f}°")
                if 'right_hip' in angles:
                    st.metric("Right Hip", f"{angles['right_hip']:.1f}°")
            else:
                st.warning("No pose detected in current frame")
        else:
            st.info("Process a frame to see angle measurements")
    
    # Footer
    st.markdown("---")
    st.markdown("**Pose Analysis Studio** - Real-time pose detection with angle measurements")

if __name__ == "__main__":
    main()
