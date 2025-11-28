#!/usr/bin/env python3
"""
Advanced Pose Analysis UI with enhanced angle calculations and analysis features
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
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configure Streamlit page
st.set_page_config(
    page_title="Advanced Pose Analysis Studio",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AdvancedPoseAnalyzer:
    """Advanced pose analyzer with comprehensive angle calculations."""
    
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
        
        # Define landmark indices
        self.landmark_indices = {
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
        
        # Store analysis data
        self.analysis_data = []
    
    def calculate_angle_3d(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """Calculate 3D angle between three points."""
        v1 = point1 - point2
        v2 = point3 - point2
        
        # Calculate angle using dot product
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def calculate_angle_2d(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """Calculate 2D angle between three points (ignoring Z coordinate)."""
        p1_2d = point1[:2]
        p2_2d = point2[:2]
        p3_2d = point3[:2]
        
        return self.calculate_angle_3d(p1_2d, p2_2d, p3_2d)
    
    def get_landmark_coords(self, landmarks, landmark_id: int) -> Optional[np.ndarray]:
        """Get 3D coordinates of a specific landmark."""
        if landmark_id < len(landmarks.landmark):
            landmark = landmarks.landmark[landmark_id]
            return np.array([landmark.x, landmark.y, landmark.z])
        return None
    
    def calculate_comprehensive_angles(self, landmarks) -> Dict[str, float]:
        """Calculate comprehensive angles for detailed pose analysis."""
        angles = {}
        coords = {}
        
        # Get all landmark coordinates
        for name, idx in self.landmark_indices.items():
            coords[name] = self.get_landmark_coords(landmarks, idx)
        
        try:
            # Knee angles (hip-knee-ankle)
            if all(coords[k] is not None for k in ['left_hip', 'left_knee', 'left_ankle']):
                angles['left_knee'] = self.calculate_angle_3d(
                    coords['left_hip'], coords['left_knee'], coords['left_ankle']
                )
            
            if all(coords[k] is not None for k in ['right_hip', 'right_knee', 'right_ankle']):
                angles['right_knee'] = self.calculate_angle_3d(
                    coords['right_hip'], coords['right_knee'], coords['right_ankle']
                )
            
            # Elbow angles (shoulder-elbow-wrist)
            if all(coords[k] is not None for k in ['left_shoulder', 'left_elbow', 'left_wrist']):
                angles['left_elbow'] = self.calculate_angle_3d(
                    coords['left_shoulder'], coords['left_elbow'], coords['left_wrist']
                )
            
            if all(coords[k] is not None for k in ['right_shoulder', 'right_elbow', 'right_wrist']):
                angles['right_elbow'] = self.calculate_angle_3d(
                    coords['right_shoulder'], coords['right_elbow'], coords['right_wrist']
                )
            
            # Hip angles (shoulder-hip-knee)
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'left_knee']):
                angles['left_hip'] = self.calculate_angle_3d(
                    coords['left_shoulder'], coords['left_hip'], coords['left_knee']
                )
            
            if all(coords[k] is not None for k in ['right_shoulder', 'right_hip', 'right_knee']):
                angles['right_hip'] = self.calculate_angle_3d(
                    coords['right_shoulder'], coords['right_hip'], coords['right_knee']
                )
            
            # Shoulder angles (nose-shoulder-elbow)
            if all(coords[k] is not None for k in ['nose', 'left_shoulder', 'left_elbow']):
                angles['left_shoulder'] = self.calculate_angle_3d(
                    coords['nose'], coords['left_shoulder'], coords['left_elbow']
                )
            
            if all(coords[k] is not None for k in ['nose', 'right_shoulder', 'right_elbow']):
                angles['right_shoulder'] = self.calculate_angle_3d(
                    coords['nose'], coords['right_shoulder'], coords['right_elbow']
                )
            
            # Ankle angles (knee-ankle-heel)
            if all(coords[k] is not None for k in ['left_knee', 'left_ankle', 'left_heel']):
                angles['left_ankle'] = self.calculate_angle_3d(
                    coords['left_knee'], coords['left_ankle'], coords['left_heel']
                )
            
            if all(coords[k] is not None for k in ['right_knee', 'right_ankle', 'right_heel']):
                angles['right_ankle'] = self.calculate_angle_3d(
                    coords['right_knee'], coords['right_ankle'], coords['right_heel']
                )
            
            # Wrist angles (elbow-wrist-finger)
            if all(coords[k] is not None for k in ['left_elbow', 'left_wrist', 'left_index']):
                angles['left_wrist'] = self.calculate_angle_3d(
                    coords['left_elbow'], coords['left_wrist'], coords['left_index']
                )
            
            if all(coords[k] is not None for k in ['right_elbow', 'right_wrist', 'right_index']):
                angles['right_wrist'] = self.calculate_angle_3d(
                    coords['right_elbow'], coords['right_wrist'], coords['right_index']
                )
            
            # Additional body alignment angles
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'right_hip']):
                angles['torso_rotation'] = self.calculate_angle_3d(
                    coords['left_shoulder'], coords['left_hip'], coords['right_hip']
                )
            
            # Spine alignment (nose-hip-hip)
            if all(coords[k] is not None for k in ['nose', 'left_hip', 'right_hip']):
                angles['spine_alignment'] = self.calculate_angle_3d(
                    coords['nose'], coords['left_hip'], coords['right_hip']
                )
            
        except Exception as e:
            st.error(f"Error calculating angles: {e}")
        
        return angles
    
    def draw_pose_with_enhanced_annotations(self, frame: np.ndarray, landmarks, angles: Dict[str, float]) -> np.ndarray:
        """Draw pose with enhanced angle annotations and color coding."""
        h, w, _ = frame.shape
        
        # Draw MediaPipe pose
        self.mp_drawing.draw_landmarks(
            frame,
            landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=self.mp_drawing_styles.get_default_pose_connections_style()
        )
        
        # Color-coded angle annotations
        angle_colors = {
            'knee': (0, 255, 0),      # Green
            'elbow': (255, 0, 0),     # Blue
            'hip': (0, 0, 255),       # Red
            'shoulder': (255, 255, 0), # Cyan
            'ankle': (255, 0, 255),   # Magenta
            'wrist': (0, 255, 255),   # Yellow
            'torso': (128, 0, 128),   # Purple
            'spine': (255, 165, 0)    # Orange
        }
        
        # Draw angle annotations with color coding
        for angle_name, angle_value in angles.items():
            if angle_value is not None:
                coords = self._get_enhanced_annotation_coords(landmarks, angle_name)
                if coords:
                    x, y = coords
                    color = self._get_angle_color(angle_name, angle_colors)
                    
                    # Draw angle text with background
                    text = f"{angle_name}: {angle_value:.1f}°"
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Draw background rectangle
                    cv2.rectangle(frame, 
                                 (int(x * w) - 5, int(y * h) - text_size[1] - 5),
                                 (int(x * w) + text_size[0] + 5, int(y * h) + 5),
                                 (0, 0, 0), -1)
                    
                    # Draw text
                    cv2.putText(frame, text, 
                              (int(x * w), int(y * h) - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def _get_enhanced_annotation_coords(self, landmarks, angle_name: str) -> Optional[Tuple[float, float]]:
        """Get enhanced coordinates for angle annotation placement."""
        coord_map = {
            'left_knee': (self.landmark_indices['left_knee'], -0.1),
            'right_knee': (self.landmark_indices['right_knee'], -0.1),
            'left_elbow': (self.landmark_indices['left_elbow'], -0.1),
            'right_elbow': (self.landmark_indices['right_elbow'], -0.1),
            'left_hip': (self.landmark_indices['left_hip'], -0.1),
            'right_hip': (self.landmark_indices['right_hip'], -0.1),
            'left_shoulder': (self.landmark_indices['left_shoulder'], -0.1),
            'right_shoulder': (self.landmark_indices['right_shoulder'], -0.1),
            'left_ankle': (self.landmark_indices['left_ankle'], 0.1),
            'right_ankle': (self.landmark_indices['right_ankle'], 0.1),
            'left_wrist': (self.landmark_indices['left_wrist'], -0.1),
            'right_wrist': (self.landmark_indices['right_wrist'], -0.1),
            'torso_rotation': (self.landmark_indices['left_hip'], -0.2),
            'spine_alignment': (self.landmark_indices['nose'], -0.2)
        }
        
        if angle_name in coord_map:
            landmark_idx, y_offset = coord_map[angle_name]
            if landmark_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[landmark_idx]
                return landmark.x, landmark.y + y_offset
        
        return None
    
    def _get_angle_color(self, angle_name: str, color_map: Dict[str, Tuple[int, int, int]]) -> Tuple[int, int, int]:
        """Get color for angle annotation based on body part."""
        for part, color in color_map.items():
            if part in angle_name:
                return color
        return (255, 255, 255)  # Default white
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Process a single frame and return annotated frame with angles."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        angles = {}
        if results.pose_landmarks:
            angles = self.calculate_comprehensive_angles(results.pose_landmarks)
            frame = self.draw_pose_with_enhanced_annotations(frame, results.pose_landmarks, angles)
        
        return frame, angles
    
    def analyze_video_sequence(self, video_path: str, sample_rate: int = 10) -> pd.DataFrame:
        """Analyze entire video sequence and return DataFrame with angle data."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return pd.DataFrame()
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        analysis_data = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:  # Sample every nth frame
                _, angles = self.process_frame(frame)
                if angles:
                    row_data = {'frame': frame_count, 'timestamp': frame_count / fps}
                    row_data.update(angles)
                    analysis_data.append(row_data)
            
            frame_count += 1
        
        cap.release()
        return pd.DataFrame(analysis_data)

def main():
    """Main Streamlit application."""
    st.title("🏃 Advanced Pose Analysis Studio")
    st.markdown("Comprehensive pose analysis with detailed angle measurements and video analytics")
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = AdvancedPoseAnalyzer()
    if 'video_file' not in st.session_state:
        st.session_state.video_file = None
    if 'frame_number' not in st.session_state:
        st.session_state.frame_number = 0
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = None
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Video Upload")
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file to analyze poses"
        )
        
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                st.session_state.video_file = tmp_file.name
            st.success(f"Video uploaded: {uploaded_file.name}")
        
        st.header("🎛️ Analysis Settings")
        
        # Model settings
        model_complexity = st.selectbox("Model Complexity", [0, 1, 2], index=1)
        min_detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.5, 0.1)
        min_tracking_confidence = st.slider("Tracking Confidence", 0.0, 1.0, 0.5, 0.1)
        
        # Update analyzer
        st.session_state.analyzer.pose = st.session_state.analyzer.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Video analysis options
        st.header("📊 Video Analysis")
        if st.button("🔍 Analyze Full Video"):
            if st.session_state.video_file:
                with st.spinner("Analyzing video... This may take a while."):
                    st.session_state.analysis_data = st.session_state.analyzer.analyze_video_sequence(
                        st.session_state.video_file, sample_rate=5
                    )
                st.success("Video analysis complete!")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎬 Frame Analysis", "📈 Video Analytics", "📊 Data Export"])
    
    with tab1:
        if st.session_state.video_file:
            cap = cv2.VideoCapture(st.session_state.video_file)
            
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.subheader("📹 Frame Analysis")
                    
                    # Frame navigation
                    frame_number = st.slider(
                        "Frame", 0, total_frames - 1, st.session_state.frame_number, 1
                    )
                    st.session_state.frame_number = frame_number
                    
                    # Process current frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.frame_number)
                    ret, frame = cap.read()
                    
                    if ret:
                        processed_frame, angles = st.session_state.analyzer.process_frame(frame)
                        processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                        st.image(processed_frame_rgb, caption=f"Frame {st.session_state.frame_number}", use_column_width=True)
                
                with col2:
                    st.subheader("📊 Current Angles")
                    
                    if 'angles' in locals() and angles:
                        # Organize angles by body part
                        body_parts = {
                            '🦵 Legs': ['left_knee', 'right_knee', 'left_ankle', 'right_ankle'],
                            '💪 Arms': ['left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'],
                            '🏃 Core': ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder'],
                            '🧍 Alignment': ['torso_rotation', 'spine_alignment']
                        }
                        
                        for part_name, angle_names in body_parts.items():
                            st.markdown(f"### {part_name}")
                            for angle_name in angle_names:
                                if angle_name in angles:
                                    st.metric(angle_name.replace('_', ' ').title(), f"{angles[angle_name]:.1f}°")
                    else:
                        st.warning("No pose detected")
                
                cap.release()
            else:
                st.error("Could not open video file")
        else:
            st.info("👆 Please upload a video file to begin analysis")
    
    with tab2:
        st.subheader("📈 Video Analytics")
        
        if st.session_state.analysis_data is not None and not st.session_state.analysis_data.empty:
            df = st.session_state.analysis_data
            
            # Angle trends over time
            st.markdown("### 📊 Angle Trends Over Time")
            
            # Select angles to plot
            available_angles = [col for col in df.columns if col not in ['frame', 'timestamp']]
            selected_angles = st.multiselect(
                "Select angles to plot:",
                available_angles,
                default=available_angles[:6] if len(available_angles) > 6 else available_angles
            )
            
            if selected_angles:
                fig = go.Figure()
                
                for angle in selected_angles:
                    fig.add_trace(go.Scatter(
                        x=df['timestamp'],
                        y=df[angle],
                        mode='lines',
                        name=angle.replace('_', ' ').title(),
                        line=dict(width=2)
                    ))
                
                fig.update_layout(
                    title="Angle Measurements Over Time",
                    xaxis_title="Time (seconds)",
                    yaxis_title="Angle (degrees)",
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Statistics
            st.markdown("### 📊 Statistical Summary")
            
            if selected_angles:
                stats_df = df[selected_angles].describe()
                st.dataframe(stats_df, use_container_width=True)
            
            # Correlation matrix
            if len(selected_angles) > 1:
                st.markdown("### 🔗 Angle Correlations")
                corr_matrix = df[selected_angles].corr()
                
                fig_corr = px.imshow(
                    corr_matrix,
                    text_auto=True,
                    aspect="auto",
                    title="Angle Correlation Matrix"
                )
                st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("👆 Upload a video and click 'Analyze Full Video' to see analytics")
    
    with tab3:
        st.subheader("📊 Data Export")
        
        if st.session_state.analysis_data is not None and not st.session_state.analysis_data.empty:
            df = st.session_state.analysis_data
            
            # Download options
            st.markdown("### 💾 Export Options")
            
            # CSV download
            csv = df.to_csv(index=False)
            st.download_button(
                label="📄 Download CSV",
                data=csv,
                file_name="pose_analysis_data.csv",
                mime="text/csv"
            )
            
            # JSON download
            json_data = df.to_json(orient='records', indent=2)
            st.download_button(
                label="📄 Download JSON",
                data=json_data,
                file_name="pose_analysis_data.json",
                mime="application/json"
            )
            
            # Data preview
            st.markdown("### 👀 Data Preview")
            st.dataframe(df.head(20), use_container_width=True)
            
            # Summary statistics
            st.markdown("### 📈 Summary Statistics")
            summary_stats = df.describe()
            st.dataframe(summary_stats, use_container_width=True)
        else:
            st.info("👆 Analyze a video to see export options")

if __name__ == "__main__":
    main()
