#!/usr/bin/env python3
"""
Reference Angle Analyzer
Analyzes reference images/videos to calculate ideal angles for each stance
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import json
import os


class ReferenceAngleAnalyzer:
    """Analyzes reference images/videos to determine ideal angles."""
    
    def __init__(self):
        """Initialize the reference analyzer."""
        self.references = {
            'left': {
                'en_garde': [],
                'lunge': []
            },
            'right': {
                'en_garde': [],
                'lunge': []
            }
        }
        self.ideal_angles = {
            'left': {
                'en_garde': {},
                'lunge': {}
            },
            'right': {
                'en_garde': {},
                'lunge': {}
            }
        }
        self.min_error_deviation = 5.0
    
    def analyze_reference_video(self, video_path: str, stance_type: str, pose_analyzer) -> Dict:
        """
        Analyze a reference video to extract angle data.
        
        Args:
            video_path: Path to reference video
            stance_type: 'en_garde' or 'lunge'
            pose_analyzer: PoseAnalyzer instance
            
        Returns:
            Dictionary with angle statistics
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        all_angles = []
        frame_count = 0
        valid_frames = 0
        
        print(f"\nAnalyzing {stance_type} reference video: {os.path.basename(video_path)}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame - learn from ALL frames, don't filter by hardcoded ranges
            _, angles, _ = pose_analyzer.process_frame(frame)
            
            # Learn from ALL frames where pose is detected - no filtering
            if angles:
                all_angles.append(angles)
                valid_frames += 1
        
        cap.release()
        
        print(f"  Total frames: {frame_count}")
        print(f"  Frames with pose detected: {valid_frames}")
        
        if valid_frames == 0:
            print(f"  ⚠️  WARNING: No frames with pose detected in video!")
            return {}
        
        # Calculate statistics for each angle
        angle_stats = self._calculate_angle_statistics(all_angles)
        
        return angle_stats
    
    def _calculate_angle_statistics(self, angle_data: List[Dict]) -> Dict:
        """Calculate mean, std, min, max for each angle."""
        if not angle_data:
            return {}
        
        # Collect all angles by name
        angle_collections = {}
        for frame_angles in angle_data:
            for angle_name, value in frame_angles.items():
                if value is not None and not np.isnan(value):
                    if angle_name not in angle_collections:
                        angle_collections[angle_name] = []
                    angle_collections[angle_name].append(value)
        
        # Calculate statistics
        stats = {}
        for angle_name, values in angle_collections.items():
            if values:
                stats[angle_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'median': float(np.median(values)),
                    'count': len(values)
                }
        
        return stats
    
    def analyze_reference_image(self, image_path: str, stance_type: str, pose_analyzer) -> Dict:
        """
        Analyze a reference image to extract angle data.
        Learn angles directly from this image - no validation, comparison, or position filtering.
        
        Args:
            image_path: Path to reference image
            stance_type: 'en_garde' or 'lunge'
            pose_analyzer: PoseAnalyzer instance
            
        Returns:
            Dictionary with angle statistics
        """
        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Cannot open image: {image_path}")
        
        print(f"\nAnalyzing {stance_type} reference image: {os.path.basename(image_path)}")
        
        # Process image directly with MediaPipe - bypass position filtering for reference learning
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose_analyzer.pose.process(rgb_frame)
        
        # Check if any pose is detected (don't filter by position)
        if not results.pose_landmarks:
            print(f"  ⚠️  WARNING: No pose detected in image!")
            return {}
        
        # Use the first detected pose (or all poses if multiple) - don't filter by left/right side
        landmarks = results.pose_landmarks
        
        # Calculate angles directly from landmarks - no position filtering
        angles = pose_analyzer.calculate_all_angles(landmarks)
        
        if not angles:
            print(f"  ⚠️  WARNING: Could not calculate angles from detected pose!")
            print(f"    This may happen if required landmarks are not visible.")
            return {}
        
        # Learn angles directly from the image - no validation or comparison
        # Create stats directly from the angles in this image
        # Since we only have one measurement, stats will have std=0
        stats = {}
        for angle_name, value in angles.items():
            if value is not None and not np.isnan(value):
                stats[angle_name] = {
                    'mean': float(value),
                    'std': 0.0,  # Single measurement, no variation
                    'min': float(value),
                    'max': float(value),
                    'median': float(value),
                    'count': 1
                }
        
        print(f"  ✅ Extracted {len(stats)} angles from image")
        return stats
    
    def _normalize_handedness(self, handedness: str) -> str:
        handedness = (handedness or 'right').lower()
        return 'left' if handedness.startswith('l') else 'right'
    
    def add_reference(self, handedness: str, stance_type: str, file_path: str, pose_analyzer, is_image: bool = False) -> Dict:
        """
        Add a reference image or video for a specific handedness and stance.
        """
        handedness = self._normalize_handedness(handedness)
        if is_image:
            stats = self.analyze_reference_image(file_path, stance_type, pose_analyzer)
        else:
            stats = self.analyze_reference_video(file_path, stance_type, pose_analyzer)
        
        if stats:
            self.references[handedness][stance_type].append({
                'path': file_path,
                'stats': stats,
                'type': 'image' if is_image else 'video',
                'handedness': handedness,
                'stance': stance_type
            })
            self._update_ideal_angles(handedness, stance_type)
        return stats
    
    def add_en_garde_reference(self, file_path: str, pose_analyzer, handedness: str = 'right', is_image: bool = False) -> Dict:
        """Add an en garde reference."""
        return self.add_reference(handedness, 'en_garde', file_path, pose_analyzer, is_image=is_image)
    
    def add_lunge_reference(self, file_path: str, pose_analyzer, handedness: str = 'right', is_image: bool = False) -> Dict:
        """Add a lunge reference."""
        return self.add_reference(handedness, 'lunge', file_path, pose_analyzer, is_image=is_image)
    
    def _update_ideal_angles(self, handedness: str, stance_type: str):
        """Update ideal angles by averaging all reference images/videos."""
        handedness = self._normalize_handedness(handedness)
        references = self.references[handedness][stance_type]
        
        if not references:
            return
        
        # Collect all angle names
        all_angle_names = set()
        for ref in references:
            all_angle_names.update(ref['stats'].keys())
        
        # Build ideal angle model using the full motion range from the reference video
        ideal = {}
        for angle_name in all_angle_names:
            means = []
            stds = []
            mins = []
            maxs = []
            
            for ref in references:
                if angle_name in ref['stats']:
                    stats = ref['stats'][angle_name]
                    means.append(stats['mean'])
                    stds.append(stats['std'])
                    mins.append(stats['min'])
                    maxs.append(stats['max'])
            
            if means:
                ideal_value = float(np.mean(means))
                mean_std = float(np.mean(stds))
                
                # Core tolerance (not used for hard errors, kept for debugging/metadata)
                if mean_std == 0.0:
                    base_tolerance = 20.0
                else:
                    base_tolerance = max(mean_std * 1.5, 20.0)
                
                # Use the full observed range of motion from the reference,
                # and give it a 20° margin on BOTH sides so intermediate
                # lunge frames (from en garde to final lunge) stay valid.
                global_min = float(np.min(mins))
                global_max = float(np.max(maxs))
                min_acceptable = global_min - 20.0
                max_acceptable = global_max + 20.0
                
                ideal[angle_name] = {
                    'ideal_value': ideal_value,
                    'tolerance': base_tolerance,
                    'min_acceptable': min_acceptable,
                    'max_acceptable': max_acceptable
                }
        
        self.ideal_angles[handedness][stance_type] = ideal
        
        print(f"\n✅ Updated ideal {stance_type} angles for {handedness} handedness from {len(references)} reference(s)")

    def refresh_ideals(self):
        """Recalculate ideal angles for all stored references."""
        for handedness in ['left', 'right']:
            for stance in ['en_garde', 'lunge']:
                self._update_ideal_angles(handedness, stance)
    
    def get_ideal_angles(self, stance_type: str, handedness: str = 'right') -> Dict:
        """Get ideal angles for a stance type."""
        handedness = self._normalize_handedness(handedness)
        return self.ideal_angles.get(handedness, {}).get(stance_type, {})
    
    def evaluate_angles(self, angles: Dict[str, float], stance_type: str, handedness: str = 'right') -> Dict:
        """
        Evaluate angles against ideal reference angles.
        
        Returns:
            Dictionary with evaluation results
        """
        handedness = self._normalize_handedness(handedness)
        ideal = self.ideal_angles.get(handedness, {}).get(stance_type, {})
        
        if not ideal:
            return {
                'has_reference': False,
                'message': f'No reference data for {stance_type}',
                'errors': [],
                'warnings': [],
                'perfect': []
            }
        
        errors = []
        warnings = []
        perfect = []
        
        for angle_name, angle_value in angles.items():
            if angle_value is None or np.isnan(angle_value):
                continue
            
            if angle_name not in ideal:
                continue
            
            ideal_data = ideal[angle_name]
            ideal_value = ideal_data['ideal_value']
            min_acceptable = ideal_data['min_acceptable']
            max_acceptable = ideal_data['max_acceptable']
            
            deviation = abs(angle_value - ideal_value)
            
            if deviation <= self.min_error_deviation:
                perfect.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation
                })
                continue

            # Only flag as error if outside the learned motion range (+/- 20° margin)
            if angle_value < min_acceptable or angle_value > max_acceptable:
                errors.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation,
                    'message': f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}° (ideal: {ideal_value:.1f}°, off by {deviation:.1f}°)"
                })
            else:
                # Within 20 degree margin but outside strict 5° window - still acceptable
                perfect.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation
                })
        
        return {
            'has_reference': True,
            'stance': stance_type,
            'errors': errors,
            'warnings': [],  # Removed - only using 20 degree margin (errors or perfect)
            'perfect': perfect,
            'total_evaluated': len(errors) + len(perfect),
            'accuracy_score': (len(perfect) / (len(errors) + len(perfect)) * 100) 
                             if (len(errors) + len(perfect)) > 0 else 0
        }
    
    def save_references(self, filepath: str):
        """Save reference data to file."""
        data = {
            'references': self.references,
            'ideal_angles': self.ideal_angles
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n💾 Saved reference data to {filepath}")
    
    def load_references(self, filepath: str):
        """Load reference data from file."""
        if not os.path.exists(filepath):
            return False
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        if 'references' in data:
            self.references = data.get('references', self.references)
        else:
            # Backward compatibility with older format
            en_garde = data.get('en_garde_references', [])
            lunge = data.get('lunge_references', [])
            self.references = {
                'left': {'en_garde': [], 'lunge': []},
                'right': {'en_garde': en_garde, 'lunge': lunge}
            }
        default_ideal = {
            'left': {'en_garde': {}, 'lunge': {}},
            'right': {'en_garde': {}, 'lunge': {}}
        }
        stored_ideal = data.get('ideal_angles', default_ideal)
        # Ensure structure matches new format
        if 'left' in stored_ideal and 'right' in stored_ideal:
            self.ideal_angles = stored_ideal
        else:
            self.ideal_angles = default_ideal
            self.ideal_angles['right']['en_garde'] = stored_ideal.get('en_garde', {})
            self.ideal_angles['right']['lunge'] = stored_ideal.get('lunge', {})
        
        print(f"\n📂 Loaded reference data from {filepath}")
        for handedness in ['left', 'right']:
            print(f"  {handedness.title()} En Garde references: {len(self.references[handedness]['en_garde'])}")
            print(f"  {handedness.title()} Lunge references: {len(self.references[handedness]['lunge'])}")
        
        return True
    
    def get_summary(self) -> str:
        """Get a summary of reference data."""
        summary = "📊 Reference Data Summary\n"
        summary += "=" * 40 + "\n\n"
        for handedness in ['left', 'right']:
            summary += f"{handedness.title()} Handed\n"
            summary += f"  En Garde References: {len(self.references[handedness]['en_garde'])}\n"
            if self.ideal_angles[handedness]['en_garde']:
                summary += f"    Tracked angles: {len(self.ideal_angles[handedness]['en_garde'])}\n"
            summary += f"  Lunge References: {len(self.references[handedness]['lunge'])}\n"
            if self.ideal_angles[handedness]['lunge']:
                summary += f"    Tracked angles: {len(self.ideal_angles[handedness]['lunge'])}\n"
            summary += "\n"
        
        return summary

