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
        self._coaching_templates = {
            'knee': "Drive through the toes and keep the knee tracking over the foot.",
            'hip': "Keep your hips level and square to the target.",
            'shoulder': "Relax your shoulders and pull the blade-supporting arm back.",
            'elbow': "Stay bent just enough to offer reach without locking the arm.",
            'wrist': "Keep the wrist firm but flexible so the blade follows the arm.",
            'ankle': "Plant the foot firmly and keep weight balanced over the toes.",
            'foot_angle': "Stack the foot in line with your stance, no cruising inside/outside.",
            'torso_angle': "Keep the torso rotated toward the opponent without collapsing.",
            'spine_alignment': "Lift through the spine and keep the shoulders over the hips."
        }
    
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
                ideal_value = float(np.median(means))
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
                range_span = max(global_max - global_min, 1.0)
                margin = range_span * 0.05
                min_acceptable = global_min - margin
                max_acceptable = global_max + margin
                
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
        accuracy_contributions = []
        angle_confidences = {}
        angle_statuses = {}
        angle_ranges = {}
        
        for angle_name, angle_value in angles.items():
            if angle_value is None or np.isnan(angle_value):
                continue
            
            if angle_name not in ideal:
                continue
            
            if not self._should_evaluate_angle(angle_name, handedness):
                continue

            ideal_data = ideal[angle_name]
            ideal_value = ideal_data['ideal_value']
            min_acceptable = ideal_data['min_acceptable']
            max_acceptable = ideal_data['max_acceptable']
            
            deviation = abs(angle_value - ideal_value)
            tolerance = max(ideal_data.get('tolerance', self.min_error_deviation), self.min_error_deviation)
            if tolerance <= 0:
                tolerance = self.min_error_deviation
            outside_range = angle_value < min_acceptable or angle_value > max_acceptable
            status = 'perfect' if deviation <= self.min_error_deviation and not outside_range else \
                     'warning' if deviation <= tolerance and not outside_range else 'error'
            score = self._calculate_accuracy_contribution(deviation, tolerance, outside_range)
            accuracy_contributions.append(score)
            angle_confidences[angle_name] = max(0.0, min(1.0, score)) * 100.0
            angle_ranges[angle_name] = {
                'min': min_acceptable,
                'max': max_acceptable
            }
            base_min = ideal_data.get('min', min_acceptable)
            base_max = ideal_data.get('max', max_acceptable)
            if base_min <= angle_value <= base_max:
                status = 'good'
            elif angle_value < base_min - 5.0 or angle_value > base_max + 5.0:
                status = 'error'
            else:
                status = 'warning'
            angle_statuses[angle_name] = status
            feedback = self._angle_coaching_tip(angle_name, deviation, status)

            if deviation <= self.min_error_deviation and not outside_range:
                perfect.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation,
                    'feedback': feedback
                })
                continue
            
            detail = (
                f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}° "
                f"(ideal: {ideal_value:.1f}°, off by {deviation:.1f}°)"
            )
            if deviation <= tolerance and not outside_range:
                warnings.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation,
                    'feedback': feedback,
                    'message': detail
                })
            else:
                errors.append({
                    'angle': angle_name,
                    'current': angle_value,
                    'ideal': ideal_value,
                    'deviation': deviation,
                    'feedback': feedback,
                    'message': detail
                })
        total_scores = len(errors) + len(perfect) + len(warnings)
        accuracy_score = (
            sum(accuracy_contributions) / total_scores * 100.0
            if total_scores > 0 else 0.0
        )

        result = {
            'has_reference': True,
            'stance': stance_type,
            'errors': errors,
            'warnings': warnings,
            'perfect': perfect,
            'total_evaluated': total_scores,
            'accuracy_score': accuracy_score
        }
        if angle_confidences:
            result['angle_confidence'] = angle_confidences
        if angle_statuses:
            result['angle_status'] = angle_statuses
        if angle_ranges:
            result['angle_ranges'] = angle_ranges
        return result
    
    def _should_evaluate_angle(self, angle_name: str, handedness: str) -> bool:
        """Skip non-dominant arm angles based on handedness."""
        if handedness == 'right':
            return angle_name not in {'left_shoulder', 'left_elbow', 'left_wrist'}
        if handedness == 'left':
            return angle_name not in {'right_shoulder', 'right_elbow', 'right_wrist'}
        return True

    def _calculate_accuracy_contribution(self, deviation: float, tolerance: float, outside_range: bool) -> float:
        """Score how well a joint matches the reference without being too punitive."""
        if outside_range:
            return 0.25
        if deviation <= self.min_error_deviation:
            return 1.0

        if deviation <= tolerance:
            available_span = max(tolerance - self.min_error_deviation, 0.1)
            ratio = (deviation - self.min_error_deviation) / available_span
            ratio = min(max(ratio, 0.0), 1.0)
            return 0.6 + (1.0 - ratio) * 0.4

        over_ratio = min(max((deviation - tolerance) / max(tolerance, 1.0), 0.0), 1.0)
        return 0.35 + (1.0 - over_ratio) * 0.25

    def _angle_coaching_tip(self, angle_name: str, deviation: float, status: str) -> str:
        """Return a coaching cue for the requested angle and severity."""
        key = angle_name
        for prefix in ('left_', 'right_'):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        template = self._coaching_templates.get(key, "Keep this joint steady and controlled.")
        if status == 'perfect':
            return f"{template} Keep it locked in."
        if status == 'warning':
            return f"{template} Slight drift—look for a small correction."
        return f"{template} Heavy deviation—reset your posture before continuing."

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

