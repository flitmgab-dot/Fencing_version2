#!/usr/bin/env python3
"""
Fencing Pose Analysis using MediaPipe
Analyzes fencing video and extracts skeletal pose data with visualization.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from typing import List, Tuple, Optional
import json
from datetime import datetime


class FencingPoseAnalyzer:
    """Main class for analyzing fencing poses using MediaPipe."""
    
    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5, 
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the pose analyzer.
        
        Args:
            model_complexity: MediaPipe model complexity (0, 1, or 2)
            min_detection_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for pose tracking
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize MediaPipe Pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Pose landmark connections for drawing
        self.pose_connections = self.mp_pose.POSE_CONNECTIONS
        
        # Fencing-specific pose data storage
        self.pose_data = []
        self.frame_count = 0
        
    def process_video(self, input_path: str, output_path: str = None, 
                     save_landmarks: bool = True, display: bool = True) -> dict:
        """
        Process the fencing video and extract pose data.
        
        Args:
            input_path: Path to input video file
            output_path: Path to save output video (optional)
            save_landmarks: Whether to save landmark data to JSON
            display: Whether to display video during processing
            
        Returns:
            Dictionary containing processing results and statistics
        """
        # Open video capture
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process each frame
        self.pose_data = []
        self.frame_count = 0
        poses_detected = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            results = self.pose.process(rgb_frame)
            
            # Draw pose landmarks if detected
            if results.pose_landmarks:
                poses_detected += 1
                self._draw_pose_landmarks(frame, results.pose_landmarks)
                self._draw_pose_connections(frame, results.pose_landmarks)
                
                # Store pose data
                if save_landmarks:
                    self._store_pose_data(results.pose_landmarks, self.frame_count)
            
            # Add frame information overlay
            self._add_info_overlay(frame, self.frame_count, total_frames, poses_detected)
            
            # Write frame to output video
            if writer:
                writer.write(frame)
            
            # Display frame
            if display:
                cv2.imshow('Fencing Pose Analysis', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            self.frame_count += 1
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        # Save landmarks data if requested
        if save_landmarks and self.pose_data:
            landmarks_path = input_path.replace('.mp4', '_landmarks.json')
            self._save_landmarks_data(landmarks_path)
        
        # Return processing statistics
        return {
            'total_frames': total_frames,
            'poses_detected': poses_detected,
            'detection_rate': poses_detected / total_frames if total_frames > 0 else 0,
            'video_properties': {
                'width': width,
                'height': height,
                'fps': fps
            },
            'landmarks_saved': save_landmarks and len(self.pose_data) > 0
        }
    
    def _draw_pose_landmarks(self, frame: np.ndarray, landmarks) -> None:
        """Draw pose landmarks on the frame."""
        self.mp_drawing.draw_landmarks(
            frame,
            landmarks,
            self.pose_connections,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )
    
    def _draw_pose_connections(self, frame: np.ndarray, landmarks) -> None:
        """Draw additional pose connections for better visualization."""
        # Get image dimensions
        h, w, _ = frame.shape
        
        # Draw custom connections with different colors for fencing analysis
        for connection in self.pose_connections:
            start_idx, end_idx = connection
            if (start_idx < len(landmarks.landmark) and 
                end_idx < len(landmarks.landmark)):
                
                start_point = landmarks.landmark[start_idx]
                end_point = landmarks.landmark[end_idx]
                
                # Convert normalized coordinates to pixel coordinates
                start_x = int(start_point.x * w)
                start_y = int(start_point.y * h)
                end_x = int(end_point.x * w)
                end_y = int(end_point.y * h)
                
                # Color code different body parts
                color = self._get_connection_color(start_idx, end_idx)
                thickness = 3
                
                cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness)
    
    def _get_connection_color(self, start_idx: int, end_idx: int) -> Tuple[int, int, int]:
        """Get color for pose connections based on body part."""
        # Define color scheme for different body parts
        colors = {
            'torso': (0, 255, 0),      # Green
            'arms': (255, 0, 0),       # Blue
            'legs': (0, 0, 255),       # Red
            'head': (255, 255, 0),     # Cyan
            'default': (255, 255, 255) # White
        }
        
        # Categorize connections based on landmark indices
        if start_idx in [11, 12, 23, 24] or end_idx in [11, 12, 23, 24]:  # Shoulders and hips
            return colors['torso']
        elif start_idx in [11, 12, 13, 14, 15, 16] or end_idx in [11, 12, 13, 14, 15, 16]:  # Arms
            return colors['arms']
        elif start_idx in [23, 24, 25, 26, 27, 28] or end_idx in [23, 24, 25, 26, 27, 28]:  # Legs
            return colors['legs']
        elif start_idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] or end_idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:  # Face
            return colors['head']
        else:
            return colors['default']
    
    def _store_pose_data(self, landmarks, frame_number: int) -> None:
        """Store pose landmark data for analysis."""
        frame_data = {
            'frame': frame_number,
            'timestamp': frame_number / 30.0,  # Assuming 30 FPS
            'landmarks': []
        }
        
        for idx, landmark in enumerate(landmarks.landmark):
            frame_data['landmarks'].append({
                'id': idx,
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
                'visibility': landmark.visibility
            })
        
        self.pose_data.append(frame_data)
    
    def _add_info_overlay(self, frame: np.ndarray, current_frame: int, 
                         total_frames: int, poses_detected: int) -> None:
        """Add information overlay to the frame."""
        # Calculate progress
        progress = (current_frame / total_frames) * 100 if total_frames > 0 else 0
        
        # Add text overlays
        info_text = [
            f"Frame: {current_frame}/{total_frames} ({progress:.1f}%)",
            f"Poses Detected: {poses_detected}",
            f"Detection Rate: {(poses_detected/current_frame)*100:.1f}%" if current_frame > 0 else "Detection Rate: 0%"
        ]
        
        y_offset = 30
        for text in info_text:
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25
    
    def _save_landmarks_data(self, output_path: str) -> None:
        """Save landmarks data to JSON file."""
        data = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'total_frames': len(self.pose_data),
                'landmark_count': len(self.pose_data[0]['landmarks']) if self.pose_data else 0
            },
            'pose_data': self.pose_data
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Landmarks data saved to: {output_path}")
    
    def analyze_fencing_poses(self, landmarks_data_path: str) -> dict:
        """
        Analyze fencing-specific pose characteristics.
        
        Args:
            landmarks_data_path: Path to saved landmarks JSON file
            
        Returns:
            Dictionary containing fencing analysis results
        """
        with open(landmarks_data_path, 'r') as f:
            data = json.load(f)
        
        pose_data = data['pose_data']
        analysis = {
            'total_frames': len(pose_data),
            'fencing_metrics': {}
        }
        
        # Analyze arm positions (fencing-specific)
        left_arm_angles = []
        right_arm_angles = []
        
        for frame_data in pose_data:
            landmarks = frame_data['landmarks']
            
            # Calculate arm angles (simplified)
            if len(landmarks) >= 16:  # Ensure we have enough landmarks
                # Left arm angle (shoulder-elbow-wrist)
                left_angle = self._calculate_angle(
                    landmarks[11], landmarks[13], landmarks[15]  # Left shoulder, elbow, wrist
                )
                left_arm_angles.append(left_angle)
                
                # Right arm angle
                right_angle = self._calculate_angle(
                    landmarks[12], landmarks[14], landmarks[16]  # Right shoulder, elbow, wrist
                )
                right_arm_angles.append(right_angle)
        
        analysis['fencing_metrics'] = {
            'left_arm_angles': {
                'mean': np.mean(left_arm_angles) if left_arm_angles else 0,
                'std': np.std(left_arm_angles) if left_arm_angles else 0,
                'range': [np.min(left_arm_angles), np.max(left_arm_angles)] if left_arm_angles else [0, 0]
            },
            'right_arm_angles': {
                'mean': np.mean(right_arm_angles) if right_arm_angles else 0,
                'std': np.std(right_arm_angles) if right_arm_angles else 0,
                'range': [np.min(right_arm_angles), np.max(right_arm_angles)] if right_arm_angles else [0, 0]
            }
        }
        
        return analysis
    
    def _calculate_angle(self, point1: dict, point2: dict, point3: dict) -> float:
        """Calculate angle between three points."""
        # Convert to numpy arrays
        p1 = np.array([point1['x'], point1['y']])
        p2 = np.array([point2['x'], point2['y']])
        p3 = np.array([point3['x'], point3['y']])
        
        # Calculate vectors
        v1 = p1 - p2
        v2 = p3 - p2
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Avoid numerical errors
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)


def main():
    """Main function to run the fencing pose analysis."""
    # Configuration
    input_video = "data/Fencing1.mp4"
    output_video = "data/Fencing1_pose_analysis.mp4"
    
    # Check if input video exists
    if not os.path.exists(input_video):
        print(f"Error: Input video not found: {input_video}")
        return
    
    print("Starting Fencing Pose Analysis...")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = FencingPoseAnalyzer(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    try:
        # Process video
        results = analyzer.process_video(
            input_path=input_video,
            output_path=output_video,
            save_landmarks=True,
            display=True
        )
        
        # Print results
        print("\nProcessing Results:")
        print(f"Total frames processed: {results['total_frames']}")
        print(f"Poses detected: {results['poses_detected']}")
        print(f"Detection rate: {results['detection_rate']:.2%}")
        print(f"Video properties: {results['video_properties']}")
        
        if results['landmarks_saved']:
            landmarks_path = input_video.replace('.mp4', '_landmarks.json')
            print(f"Landmarks data saved to: {landmarks_path}")
            
            # Perform fencing-specific analysis
            fencing_analysis = analyzer.analyze_fencing_poses(landmarks_path)
            print(f"\nFencing Analysis:")
            print(f"Left arm angle - Mean: {fencing_analysis['fencing_metrics']['left_arm_angles']['mean']:.1f}°")
            print(f"Right arm angle - Mean: {fencing_analysis['fencing_metrics']['right_arm_angles']['mean']:.1f}°")
        
        print(f"\nOutput video saved to: {output_video}")
        print("\nAnalysis complete!")
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        return


if __name__ == "__main__":
    main()
