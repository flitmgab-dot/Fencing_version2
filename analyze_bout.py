#!/usr/bin/env python3
"""
Bout Analyzer - Command Line Version
Automatically analyzes fencing bout videos against reference videos
"""

import sys
import os
import cv2
import json
from reference_angle_analyzer import ReferenceAngleAnalyzer
from fencing_stance_validator import FencingStanceValidator
from mediapipe_compat import MediaPipeCompat
import numpy as np


class SimplePoseAnalyzer:
    """Simple pose analyzer for command-line use."""
    
    def __init__(self):
        """Initialize pose analyzer."""
        self.mp_compat = MediaPipeCompat()
        self.mp_pose = self.mp_compat.mp_pose
        
        self.pose = self.mp_compat.create_pose_detector(
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Landmark indices for angle calculations
        self.landmark_indices = {
            'left_ankle': 27, 'left_knee': 25, 'left_hip': 23,
            'left_shoulder': 11, 'left_elbow': 13, 'left_wrist': 15,
            'right_ankle': 28, 'right_knee': 26, 'right_hip': 24,
            'right_shoulder': 12, 'right_elbow': 14, 'right_wrist': 16,
            'nose': 0, 'left_heel': 29, 'right_heel': 30
        }
    
    def calculate_angle(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """Calculate angle between three points."""
        v1 = point1 - point2
        v2 = point3 - point2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def get_landmark_coords(self, landmarks, landmark_id: int):
        """Get 3D coordinates of a specific landmark."""
        if landmark_id < len(landmarks.landmark):
            landmark = landmarks.landmark[landmark_id]
            return np.array([landmark.x, landmark.y, landmark.z])
        return None
    
    def calculate_all_angles(self, landmarks):
        """Calculate all relevant angles."""
        angles = {}
        coords = {}
        
        # Get landmark coordinates
        for name, idx in self.landmark_indices.items():
            coords[name] = self.get_landmark_coords(landmarks, idx)
        
        try:
            # Knee angles
            if all(coords[k] is not None for k in ['left_hip', 'left_knee', 'left_ankle']):
                angles['left_knee'] = self.calculate_angle(
                    coords['left_hip'], coords['left_knee'], coords['left_ankle']
                )
            
            if all(coords[k] is not None for k in ['right_hip', 'right_knee', 'right_ankle']):
                angles['right_knee'] = self.calculate_angle(
                    coords['right_hip'], coords['right_knee'], coords['right_ankle']
                )
            
            # Elbow angles
            if all(coords[k] is not None for k in ['left_shoulder', 'left_elbow', 'left_wrist']):
                angles['left_elbow'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_elbow'], coords['left_wrist']
                )
            
            if all(coords[k] is not None for k in ['right_shoulder', 'right_elbow', 'right_wrist']):
                angles['right_elbow'] = self.calculate_angle(
                    coords['right_shoulder'], coords['right_elbow'], coords['right_wrist']
                )
            
            # Hip angles
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'left_knee']):
                angles['left_hip'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_hip'], coords['left_knee']
                )
            
            if all(coords[k] is not None for k in ['right_shoulder', 'right_hip', 'right_knee']):
                angles['right_hip'] = self.calculate_angle(
                    coords['right_shoulder'], coords['right_hip'], coords['right_knee']
                )
            
            # Shoulder angles
            if all(coords[k] is not None for k in ['nose', 'left_shoulder', 'left_elbow']):
                angles['left_shoulder'] = self.calculate_angle(
                    coords['nose'], coords['left_shoulder'], coords['left_elbow']
                )
            
            if all(coords[k] is not None for k in ['nose', 'right_shoulder', 'right_elbow']):
                angles['right_shoulder'] = self.calculate_angle(
                    coords['nose'], coords['right_shoulder'], coords['right_elbow']
                )
            
            # Ankle angles
            if all(coords[k] is not None for k in ['left_knee', 'left_ankle', 'left_heel']):
                angles['left_ankle'] = self.calculate_angle(
                    coords['left_knee'], coords['left_ankle'], coords['left_heel']
                )
            
            if all(coords[k] is not None for k in ['right_knee', 'right_ankle', 'right_heel']):
                angles['right_ankle'] = self.calculate_angle(
                    coords['right_knee'], coords['right_ankle'], coords['right_heel']
                )
            
            # Wrist angles
            if all(coords[k] is not None for k in ['left_elbow', 'left_wrist', 'left_shoulder']):
                angles['left_wrist'] = self.calculate_angle(
                    coords['left_elbow'], coords['left_wrist'], coords['left_shoulder']
                )
            
            if all(coords[k] is not None for k in ['right_elbow', 'right_wrist', 'right_shoulder']):
                angles['right_wrist'] = self.calculate_angle(
                    coords['right_elbow'], coords['right_wrist'], coords['right_shoulder']
                )
            
            # Torso angle
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'right_hip']):
                angles['torso_angle'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_hip'], coords['right_hip']
                )
            
            # Spine alignment
            if all(coords[k] is not None for k in ['nose', 'left_hip', 'right_hip']):
                angles['spine_alignment'] = self.calculate_angle(
                    coords['nose'], coords['left_hip'], coords['right_hip']
                )
        
        except Exception as e:
            pass
        
        return angles
    
    def select_left_side_person(self, results):
        """Select ONLY person on the LEFT side."""
        if not results.pose_landmarks:
            return None
        
        landmarks = results.pose_landmarks
        
        # Calculate pose center position
        left_shoulder = landmarks.landmark[11] if len(landmarks.landmark) > 11 else None
        right_shoulder = landmarks.landmark[12] if len(landmarks.landmark) > 12 else None
        
        if left_shoulder and right_shoulder:
            pose_center_x = (left_shoulder.x + right_shoulder.x) / 2
            
            # CRITICAL: Only accept poses on LEFT side (x < 0.5)
            if pose_center_x >= 0.5:
                return None
        
        return landmarks
    
    def process_frame(self, frame):
        """Process a single frame."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        angles = {}
        if results.pose_landmarks:
            selected_landmarks = self.select_left_side_person(results)
            
            if selected_landmarks:
                angles = self.calculate_all_angles(selected_landmarks)
        
        return angles


def analyze_video(video_path: str, reference_analyzer: ReferenceAngleAnalyzer, 
                  pose_analyzer: SimplePoseAnalyzer, output_dir: str = "results"):
    """Analyze a bout video and generate results."""
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found: {video_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"📹 Analyzing Bout Video: {os.path.basename(video_path)}")
    print(f"{'='*60}\n")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video: {video_path}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video Info:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total Frames: {total_frames}")
    print()
    
    # Analyze frame by frame
    frame_count = 0
    analysis_data = []
    en_garde_frames = []
    lunge_frames = []
    standing_frames = []
    
    print("Processing frames...")
    print("="*60)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Process frame
        angles = pose_analyzer.process_frame(frame)
        
        if angles:
            # Detect stance
            left_knee = angles.get('left_knee')
            right_knee = angles.get('right_knee')
            
            stance = None
            if left_knee and right_knee:
                if left_knee >= 150 and right_knee >= 150:
                    stance = 'standing'
                    standing_frames.append(frame_count)
                elif 100 <= left_knee <= 140 and 120 <= right_knee <= 140:
                    stance = 'en_garde'
                    en_garde_frames.append(frame_count)
                elif 90 <= left_knee <= 110 and right_knee >= 160:
                    stance = 'lunge'
                    lunge_frames.append(frame_count)
            
            # Evaluate against reference angles
            evaluation = {}
            if stance in ['en_garde', 'lunge'] and reference_analyzer:
                evaluation = reference_analyzer.evaluate_angles(angles, stance)
            
            frame_data = {
                'frame': frame_count,
                'timestamp': frame_count / fps,
                'stance': stance,
                'angles': angles
            }
            
            if evaluation.get('has_reference'):
                frame_data['evaluation'] = evaluation
            
            analysis_data.append(frame_data)
        
        # Progress update
        if frame_count % 500 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {frame_count}/{total_frames} frames ({progress:.1f}%)")
    
    cap.release()
    
    # Generate summary
    print("\n" + "="*60)
    print("📊 ANALYSIS SUMMARY")
    print("="*60)
    print(f"\nTotal frames analyzed: {len(analysis_data)}")
    print(f"En Garde frames: {len(en_garde_frames)} ({len(en_garde_frames)/frame_count*100:.1f}%)")
    print(f"Lunge frames: {len(lunge_frames)} ({len(lunge_frames)/frame_count*100:.1f}%)")
    print(f"Standing frames: {len(standing_frames)} ({len(standing_frames)/frame_count*100:.1f}%)")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save detailed JSON
    json_file = os.path.join(output_dir, f"bout_analysis_{os.path.basename(video_path)}.json")
    with open(json_file, 'w') as f:
        json.dump(analysis_data, f, indent=2)
    print(f"\n💾 Detailed results saved to: {json_file}")
    
    # Generate report
    report_file = os.path.join(output_dir, f"report_{os.path.basename(video_path)}.txt")
    with open(report_file, 'w') as f:
        f.write(f"FENCING BOUT ANALYSIS REPORT\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Video: {os.path.basename(video_path)}\n")
        f.write(f"Resolution: {width}x{height}\n")
        f.write(f"Duration: {total_frames/fps:.2f} seconds\n")
        f.write(f"Total frames: {total_frames}\n\n")
        
        f.write(f"STANCE BREAKDOWN:\n")
        f.write(f"  En Garde: {len(en_garde_frames)} frames ({len(en_garde_frames)/frame_count*100:.1f}%)\n")
        f.write(f"  Lunge: {len(lunge_frames)} frames ({len(lunge_frames)/frame_count*100:.1f}%)\n")
        f.write(f"  Standing: {len(standing_frames)} frames ({len(standing_frames)/frame_count*100:.1f}%)\n\n")
        
        f.write(f"DETAILED RESULTS:\n")
        f.write(f"  See {json_file} for frame-by-frame analysis\n\n")
    
    print(f"📄 Report saved to: {report_file}")
    print(f"\n✅ Analysis complete!")


def main():
    """Main function."""
    print("🏃 Fencing Bout Analyzer - Command Line")
    print("="*60)
    
    # Load reference data
    ref_analyzer = ReferenceAngleAnalyzer()
    has_references = ref_analyzer.load_references('reference_angles.json')
    
    if not has_references:
        print("\n⚠️  WARNING: No reference videos loaded!")
        print("Please upload en garde and lunge reference videos using the GUI first.")
        print("You can run: python3 qt5_pose_analyzer.py")
        return
    
    print(ref_analyzer.get_summary())
    
    # Initialize pose analyzer
    pose_analyzer = SimplePoseAnalyzer()
    
    # Check for video argument
    if len(sys.argv) < 2:
        print("\nUsage: python3 analyze_bout.py <video_path>")
        print("Example: python3 analyze_bout.py data/bout.mp4")
        return
    
    video_path = sys.argv[1]
    
    # Analyze the video
    analyze_video(video_path, ref_analyzer, pose_analyzer)


if __name__ == "__main__":
    main()

