#!/usr/bin/env python3
"""
Qt5-based Pose Analysis Application
Desktop interface for video pose analysis with angle measurements
"""

import sys
import json
import cv2
import mediapipe as mp
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QPushButton, QLabel, QSlider, QFileDialog,
                            QGroupBox, QGridLayout, QSpinBox, QDoubleSpinBox,
                            QCheckBox, QComboBox, QTextEdit, QSplitter,
                            QFrame, QProgressBar, QMessageBox, QTabWidget,
                            QScrollArea, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QMutex, QUrl, QPointF, QRectF
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QDragEnterEvent, QDropEvent, QPainter, QPen, QBrush
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import os
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from mediapipe_compat import MediaPipeCompat
from fencing_stance_validator import FencingStanceValidator
from reference_angle_analyzer import ReferenceAngleAnalyzer

LAST_REFERENCE_PATH_STORE = os.path.expanduser("~/.pose_analysis_last_reference.json")

class PoseAnalysisWorker(QThread):
    """Worker thread for pose analysis processing."""
    
    frame_processed = pyqtSignal(np.ndarray, dict, dict)  # frame, angles, analysis
    analysis_complete = pyqtSignal(dict)  # analysis results
    
    def __init__(self, video_path: str, pose_analyzer):
        super().__init__()
        self.video_path = video_path
        self.pose_analyzer = pose_analyzer
        self.is_running = False
        self.mutex = QMutex()
    
    def run(self):
        """Process video frames for pose analysis."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return
        
        self.is_running = True
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frame_count = 0
        analysis_data = []
        
        while cap.isOpened() and self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, angles, analysis_info = self.pose_analyzer.process_frame(frame)
            
            # Emit frame with angles
            self.frame_processed.emit(processed_frame, angles, analysis_info)
            
            # Store analysis data
            if angles:
                analysis_data.append({
                    'frame': frame_count,
                    'timestamp': frame_count / fps,
                    **angles,
                    'analysis': analysis_info
                })
            
            frame_count += 1
        
        cap.release()
        
        # Emit final analysis
        self.analysis_complete.emit({
            'total_frames': total_frames,
            'analyzed_frames': len(analysis_data),
            'data': analysis_data
        })
    
    def stop(self):
        """Stop the analysis."""
        self.mutex.lock()
        self.is_running = False
        self.mutex.unlock()

class PoseAnalyzer:
    """Pose analysis class with MediaPipe integration."""
    
    def __init__(self, model_complexity=1, min_detection_confidence=0.5, 
                 min_tracking_confidence=0.5, stance_confidence_threshold=20.0,
                 confidence_alpha=0.75, confidence_beta=0.02, reference_analyzer=None):
        """Initialize pose analyzer."""
        self.mp_compat = MediaPipeCompat()
        self.mp_pose = self.mp_compat.mp_pose
        self.mp_drawing = self.mp_compat.mp_drawing
        self.mp_drawing_styles = self.mp_compat.mp_drawing_styles
        
        self.pose = self.mp_compat.create_pose_detector(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        self.current_handedness = 'right'
        
        # Initialize stance validator
        self.stance_validator = FencingStanceValidator()
        
        # Reference analyzer for ideal angles (optional)
        self.reference_analyzer = reference_analyzer
        self._lunge_action_state = {'active': False, 'min_ratio': 1.0}
        self._last_lunge_action_result: Optional[bool] = None
        self._last_lunge_action_similarity: Optional[float] = None
        self.stance_confidence_threshold = stance_confidence_threshold
        self.confidence_alpha = confidence_alpha
        self.confidence_beta = confidence_beta
        self.max_reference_score = 150.0
        
        # Store last analysis results for UI updates
        self.last_analysis = {
            'stance': 'unknown',
            'errors': [],
            'warnings': [],
            'valid': False,
            'has_reference': False,
            'source': 'none',
            'handedness': self.current_handedness,
            'accuracy': 0.0
        }
        
        # Landmark indices for angle calculations
        self.landmark_indices = {
            'left_ankle': 27, 'left_knee': 25, 'left_hip': 23,
            'left_shoulder': 11, 'left_elbow': 13, 'left_wrist': 15,
            'right_ankle': 28, 'right_knee': 26, 'right_hip': 24,
            'right_shoulder': 12, 'right_elbow': 14, 'right_wrist': 16,
            'nose': 0, 'left_heel': 29, 'right_heel': 30,
            'left_foot_index': 31, 'right_foot_index': 32
        }
        self.angle_center_map = {
            'left_knee': 'left_knee',
            'right_knee': 'right_knee',
            'left_elbow': 'left_elbow',
            'right_elbow': 'right_elbow',
            'left_hip': 'left_hip',
            'right_hip': 'right_hip',
            'left_shoulder': 'left_shoulder',
            'right_shoulder': 'right_shoulder',
            'left_ankle': 'left_ankle',
            'right_ankle': 'right_ankle',
            'left_foot_angle': 'left_foot_index',
            'right_foot_angle': 'right_foot_index',
            'left_wrist': 'left_wrist',
            'right_wrist': 'right_wrist',
            'torso_angle': 'left_hip',
            'spine_alignment': 'nose'
        }
        self.last_joint_centers: Dict[str, Optional[np.ndarray]] = {}
    
    def calculate_angle(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """Calculate angle between three points."""
        v1 = point1 - point2
        v2 = point3 - point2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        return np.degrees(angle)
    
    def get_landmark_coords(self, landmarks, landmark_id: int) -> Optional[np.ndarray]:
        """Get 3D coordinates of a specific landmark."""
        if landmark_id < len(landmarks.landmark):
            landmark = landmarks.landmark[landmark_id]
            return np.array([landmark.x, landmark.y, landmark.z])
        return None
    
    def calculate_all_angles(self, landmarks) -> Dict[str, float]:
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

            # Foot angles (heel-ankle-foot index)
            if all(coords[k] is not None for k in ['left_heel', 'left_ankle', 'left_foot_index']):
                angles['left_foot_angle'] = self.calculate_angle(
                    coords['left_heel'], coords['left_ankle'], coords['left_foot_index']
                )

            if all(coords[k] is not None for k in ['right_heel', 'right_ankle', 'right_foot_index']):
                angles['right_foot_angle'] = self.calculate_angle(
                    coords['right_heel'], coords['right_ankle'], coords['right_foot_index']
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
            
            # Additional angles for comprehensive analysis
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
            print(f"Error calculating angles: {e}")
        
        centers = {}
        for angle_name, center_key in self.angle_center_map.items():
            center_coord = coords.get(center_key)
            centers[angle_name] = center_coord
        self.last_joint_centers = centers
        return angles
    
    def set_handedness(self, handedness: str):
        """Set the current handedness context for reference evaluation."""
        if handedness and handedness.lower().startswith('l'):
            self.current_handedness = 'left'
        else:
            self.current_handedness = 'right'
        # Update last analysis metadata to reflect handedness change
        self.last_analysis['handedness'] = self.current_handedness
    
    def set_stance_confidence_threshold(self, threshold: float):
        """Adjust the min score required to confidently label a stance."""
        try:
            self.stance_confidence_threshold = float(threshold)
        except (TypeError, ValueError):
            pass
    
    def _calculate_average_deviation(self, angles: Dict[str, float], ideal_reference: Dict[str, Dict[str, float]]) -> float:
        """Compute average absolute deviation from a set of ideal angles."""
        total_dev = 0.0
        count = 0
        for angle_name, angle_value in angles.items():
            if angle_value is None or np.isnan(angle_value):
                continue
            ref = ideal_reference.get(angle_name)
            if not ref or 'ideal_value' not in ref:
                continue
            total_dev += abs(angle_value - ref['ideal_value'])
            count += 1
        if count == 0:
            return float('inf')
        return total_dev / count

    def _score_against_reference(self, angles: Dict[str, float], reference: Dict[str, Dict[str, float]],
                                 dominant_hand: str) -> int:
        """Score how well the current frame matches a particular reference stance."""
        if not reference:
            return 0

        score = 0
        for angle_name, angle_value in angles.items():
            if angle_value is None or np.isnan(angle_value):
                continue

            ref = reference.get(angle_name)
            if not ref:
                continue

            level = self._get_angle_level(angle_name, dominant_hand)
            if not level:
                continue

            deviation = abs(angle_value - ref['ideal_value'])
            base_value = self._get_level_scores(level)
            factor = self._get_deviation_factor(deviation)
            score += base_value * factor

        return score

    def _get_level_scores(self, level: str) -> int:
        """Return the base point value for a weighting level."""
        if level == 'high':
            return 15
        if level == 'middle':
            return 10
        if level == 'low':
            return 5
        return 0

    def _get_deviation_factor(self, deviation: float) -> float:
        """Return the percentage of points to award based on deviation ranges."""
        if deviation <= 10.0:
            return 1.0
        if 10.0 < deviation <= 30.0:
            return 0.5
        if 30.0 < deviation <= 50.0:
            return 0.25
        return 0.0

    def _get_angle_level(self, angle_name: str, dominant_hand: str) -> Optional[str]:
        """Map each angle to a level (high/middle/low) based on dominance."""
        dominant_hand = dominant_hand or 'right'
        dom_arm = f"{dominant_hand}_elbow"
        dom_shoulder = f"{dominant_hand}_shoulder"

        high_angles = {'left_knee', 'right_knee', 'torso_angle'}
        middle_angles = {'left_ankle', 'right_ankle', 'left_foot_angle', 'right_foot_angle'}
        low_angles = {'left_hip', 'right_hip'}

        if angle_name in high_angles or angle_name == dom_arm:
            return 'high'
        if angle_name == dom_shoulder or angle_name in middle_angles:
            return 'middle'
        if angle_name in low_angles:
            return 'low'
        return None

    def _compute_weighted_deviation_ratio(self, angles: Dict[str, float],
                                          reference: Dict[str, Dict[str, float]],
                                          dominant_hand: str) -> Optional[float]:
        """Calculate weighted deviation ratios across angles using the same high/middle/low weights."""
        if not reference:
            return None

        total_weight = 0.0
        weighted_deviation = 0.0
        for angle_name, angle_value in angles.items():
            if angle_value is None or np.isnan(angle_value):
                continue

            ref = reference.get(angle_name)
            if not ref:
                continue

            level = self._get_angle_level(angle_name, dominant_hand)
            weight = self._get_level_scores(level) if level else 0
            if weight <= 0:
                continue

            ideal_value = ref.get('ideal_value', 0.0)
            denominator = abs(ideal_value) if abs(ideal_value) > 1e-3 else 1.0
            ratio = abs(angle_value - ideal_value) / denominator
            total_weight += weight
            weighted_deviation += weight * ratio

        if total_weight == 0.0:
            return None

        return weighted_deviation / total_weight

    def _track_lunge_action(self, stance: str, ratio: Optional[float]):
        """Update the action-level lunge state machine."""
        state = self._lunge_action_state
        if stance == 'lunge':
            state['active'] = True
            if ratio is not None:
                state['min_ratio'] = min(state['min_ratio'], ratio)
            return

        if state['active']:
            best_ratio = state['min_ratio']
            action_ok = best_ratio <= 0.05
            similarity = max(0.0, min(1.0, 1.0 - best_ratio))
            self._last_lunge_action_result = action_ok
            self._last_lunge_action_similarity = similarity
            state['active'] = False
            state['min_ratio'] = 1.0

    def _select_stance_by_deviation(self, en_garde_refs, lunge_refs, en_garde_deviation, lunge_deviation) -> str:
        """Prefer the stance whose learned angles are closer to the current frame."""
        if en_garde_refs and not lunge_refs:
            return 'en_garde'
        if lunge_refs and not en_garde_refs:
            return 'lunge'
        if not en_garde_refs and not lunge_refs:
            return 'unknown'

        en_finite = np.isfinite(en_garde_deviation)
        lu_finite = np.isfinite(lunge_deviation)

        if en_finite and not lu_finite:
            return 'en_garde'
        if lu_finite and not en_finite:
            return 'lunge'

        if en_finite and lu_finite:
            return 'en_garde' if en_garde_deviation <= lunge_deviation else 'lunge'

        # Both infinite (no matching angles), default to en garde
        return 'en_garde'

    def _compute_raw_confidence(self, score: float, deviation: float) -> float:
        """Combine angular score and spatial deviation into a raw [0,1] confidence."""
        normalized_score = min(1.0, max(0.0, score / self.max_reference_score))
        spatial = 1.0 - min(1.0, max(0.0, deviation / 180.0))
        spatial_factor = spatial ** (1.0 - self.confidence_alpha)
        return normalized_score * spatial_factor

    def detect_stance_from_references(self, angles: Dict[str, float], handedness: str) -> Dict[str, Any]:
        """
        Detect stance by comparing angles to reference data.
        Only uses uploaded reference videos/images - no hardcoded values.
        """
        if not self.reference_analyzer or not angles:
            return 'unknown'
        
        handedness = self.current_handedness if not handedness else handedness
        
        # Check if we have reference data for both stances
        en_garde_refs = self.reference_analyzer.get_ideal_angles('en_garde', handedness)
        lunge_refs = self.reference_analyzer.get_ideal_angles('lunge', handedness)
        
        if not en_garde_refs and not lunge_refs:
            return {'stance': 'unknown', 'scores': {}, 'confidence_percent': {}}
        
        # Compare current angles to reference data for each stance
        en_garde_score = 0
        lunge_score = 0
        threshold = self.stance_confidence_threshold
        en_garde_deviation = self._calculate_average_deviation(angles, en_garde_refs)
        lunge_deviation = self._calculate_average_deviation(angles, lunge_refs)

        dominant_hand = self.current_handedness
        en_garde_score = self._score_against_reference(
            angles, en_garde_refs, dominant_hand
        )
        lunge_score = self._score_against_reference(
            angles, lunge_refs, dominant_hand
        )

        # Determine stance based on which reference matches better
        
        # Determine stance based on which reference matches better
        stance_by_score = None
        if en_garde_score > lunge_score and en_garde_score > threshold:
            stance_by_score = 'en_garde'
        elif lunge_score > en_garde_score and lunge_score > threshold:
            stance_by_score = 'lunge'

        fallback_stance = self._select_stance_by_deviation(
            en_garde_refs, lunge_refs, en_garde_deviation, lunge_deviation
        )

        preferred_stance = stance_by_score or fallback_stance or 'unknown'

        if stance_by_score and fallback_stance and fallback_stance != stance_by_score:
            if np.isfinite(en_garde_deviation) and np.isfinite(lunge_deviation):
                deviation_diff = abs(en_garde_deviation - lunge_deviation)
                if deviation_diff >= 5.0:
                    preferred_stance = fallback_stance
            else:
                preferred_stance = fallback_stance

        return {'stance': preferred_stance or 'unknown', 'scores': {'en_garde': en_garde_score, 'lunge': lunge_score}}

    def analyze_angles(self, angles: Dict[str, float]) -> Dict[str, Any]:
        """
        Analyze angles using ONLY uploaded reference videos/images.
        NO hardcoded angle ranges are used.
        """
        handedness = self.current_handedness
        analysis = {
            'stance': 'unknown',
            'errors': [],
            'warnings': [],
            'valid': False,
            'has_reference': False,
            'source': 'reference_only',
            'accuracy': 0.0,
            'handedness': handedness,
            'coaching': []
        }
        
        if not angles:
            return analysis
        
        # Detect stance using reference data only (no hardcoded values)
        # If no reference data, try both stances to see which one has data
        stance = 'unknown'
        stance_confidence = {}
        if self.reference_analyzer:
            stance_info = self.detect_stance_from_references(angles, handedness)
            stance = stance_info.get('stance', 'unknown')
            stance_confidence = stance_info.get('confidence_percent', {})

            # If detection failed but we have reference data, check which stance has references
            if stance == 'unknown':
                en_garde_refs = self.reference_analyzer.get_ideal_angles('en_garde', handedness)
                lunge_refs = self.reference_analyzer.get_ideal_angles('lunge', handedness)
                
                # If only one stance has references, assume that stance
                if en_garde_refs and not lunge_refs:
                    stance = 'en_garde'
                elif lunge_refs and not en_garde_refs:
                    stance = 'lunge'
                elif en_garde_refs and lunge_refs:
                    # Both have references, try en_garde first
                    stance = 'en_garde'
        
        analysis['stance'] = stance
        analysis['stance_confidence'] = stance_confidence
        lunge_refs = self.reference_analyzer.get_ideal_angles('lunge', handedness) if self.reference_analyzer else {}
        lunge_ratio = self._compute_weighted_deviation_ratio(angles, lunge_refs, handedness)
        if lunge_ratio is not None:
            similarity = max(0.0, min(1.0, 1.0 - lunge_ratio))
            analysis['lunge_similarity_percent'] = round(similarity * 100.0, 1)
            analysis['is_correct_lunge'] = lunge_ratio <= 0.05
            analysis['lunge_deviation_ratio'] = lunge_ratio

        if self._last_lunge_action_result is not None:
            analysis['lunge_action_ok'] = self._last_lunge_action_result
            if self._last_lunge_action_similarity is not None:
                analysis['lunge_action_similarity_percent'] = round(self._last_lunge_action_similarity * 100.0, 1)
            else:
                analysis['lunge_action_similarity_percent'] = None

        # Action level tracking
        self._track_lunge_action(stance, lunge_ratio)
        
        # Only evaluate if we have reference data
        if self.reference_analyzer:
            en_eval = self.reference_analyzer.evaluate_angles(angles, 'en_garde', handedness=handedness)
            lu_eval = self.reference_analyzer.evaluate_angles(angles, 'lunge', handedness=handedness)
            ref_eval = en_eval if stance == 'en_garde' else lu_eval
            if ref_eval and ref_eval.get('has_reference'):
                analysis['has_reference'] = True
                analysis['source'] = 'reference'
                accuracy_val = float(ref_eval.get('accuracy_score', 0.0) or 0.0)
                analysis['accuracy'] = accuracy_val
                analysis['angle_confidence'] = ref_eval.get('angle_confidence', {})
                analysis['angle_status'] = ref_eval.get('angle_status', {})
                for err in ref_eval.get('errors', []):
                    analysis['errors'].append({
                        'angle': err.get('angle'),
                        'deviation': float(abs(err.get('deviation', 0.0) or 0.0)),
                        'current': float(err.get('current', 0.0) or 0.0),
                        'target': float(err.get('ideal', 0.0) or 0.0),
                        'message': err.get('message', ''),
                        'source': 'reference',
                        'feedback': err.get('feedback')
                    })
                for warn in ref_eval.get('warnings', []):
                    analysis['warnings'].append({
                        'angle': warn.get('angle'),
                        'deviation': float(abs(warn.get('deviation', 0.0) or 0.0)),
                        'current': float(warn.get('current', 0.0) or 0.0),
                        'target': float(warn.get('ideal', 0.0) or 0.0),
                        'message': warn.get('message', ''),
                        'source': 'reference',
                        'feedback': warn.get('feedback')
                    })
                coaching = []
                for bucket in ('perfect', 'warnings', 'errors'):
                    for entry in ref_eval.get(bucket, []):
                        tip = entry.get('feedback')
                        if tip:
                            coaching.append({
                                'angle': entry.get('angle'),
                                'feedback': tip,
                                'severity': bucket
                            })
                analysis['coaching'] = coaching
                analysis['valid'] = len(analysis['errors']) == 0 or accuracy_val >= 90.0
                AE = float(en_eval.get('accuracy_score', 0.0) or 0.0)
                AL = float(lu_eval.get('accuracy_score', 0.0) or 0.0)
                analysis['en_accuracy'] = AE
                analysis['lu_accuracy'] = AL
                if accuracy_val < 30.0:
                    analysis['stance'] = 'unknown'
                    analysis['has_reference'] = False
                    analysis['source'] = 'reference'
                    analysis['errors'] = []
                    analysis['warnings'] = []
                    analysis['coaching'] = []
                    analysis['stance_confidence'] = {}
                else:
                    AL = float(lu_eval.get('accuracy_score', 0.0) or 0.0) if lu_eval else 0.0
                    AE = float(en_eval.get('accuracy_score', 0.0) or 0.0) if en_eval else 0.0
                    raw_diff = abs(AL - AE)
                    score_base = raw_diff + 50.0
                    final_conf = score_base * self.stance_confidence_threshold * 0.01
                    analysis['stance_confidence'] = {
                        'final': min(92.0, final_conf),
                        'winner': analysis['stance'],
                        'delta': raw_diff,
                        'en_garde': final_conf,
                        'lunge': final_conf
                    }
            else:
                analysis['source'] = 'no_reference'
                analysis['valid'] = True
        else:
            analysis['source'] = 'no_reference'
            analysis['valid'] = True
        
        return analysis
    
    def draw_pose_with_angles(self, frame: np.ndarray, landmarks, angles: Dict[str, float], analysis_info: Dict[str, Any]) -> np.ndarray:
        """Draw pose with skeleton highlights for errors and warnings."""
        h, w, _ = frame.shape
        
        # Draw MediaPipe pose using compatibility layer
        connections = self.mp_compat.get_landmark_connections()
        frame = self.mp_compat.draw_landmarks(frame, landmarks, connections)
        
        if analysis_info:
            joint_points = analysis_info.get('joint_points', {})
            confidences = analysis_info.get('angle_confidence', {})
            statuses = analysis_info.get('angle_status', {})

            for angle_name, coords in joint_points.items():
                if not coords:
                    continue
                if 'spine' in angle_name or angle_name == 'torso_angle':
                    continue
                if angle_name.startswith('nose') or angle_name.startswith('head'):
                    continue
                x, y, _ = coords
                if y < 0.2:
                    continue
                status = statuses.get(angle_name, 'good')
                color = self._get_status_color(status)
                center = (int(x * w), int(y * h))
                cv2.circle(frame, center, 3, color, -1)
        
        return frame
    
    def _get_angle_annotation_coords(self, landmarks, angle_name: str) -> Optional[Tuple[float, float]]:
        """Get coordinates for angle annotation."""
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
            'left_foot_angle': (self.landmark_indices['left_foot_index'], 0.1),
            'right_foot_angle': (self.landmark_indices['right_foot_index'], 0.1),
            'left_wrist': (self.landmark_indices['left_wrist'], -0.1),
            'right_wrist': (self.landmark_indices['right_wrist'], -0.1),
            'torso_angle': (self.landmark_indices['left_hip'], -0.2),
            'spine_alignment': (self.landmark_indices['nose'], -0.2)
        }
        
        if angle_name in coord_map:
            landmark_idx, y_offset = coord_map[angle_name]
            if landmark_idx < len(landmarks.landmark):
                landmark = landmarks.landmark[landmark_idx]
                visibility = getattr(landmark, 'visibility', 1.0)
                if visibility < 0.3:
                    return None
                x, y = landmark.x, landmark.y
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                    return x, y + y_offset
        
        return None
    
    def _get_angle_color(self, angle_name: str) -> Tuple[int, int, int]:
        """Get color for angle annotation."""
        if 'knee' in angle_name:
            return (0, 255, 0)  # Green
        elif 'elbow' in angle_name:
            return (255, 0, 0)  # Blue
        elif 'hip' in angle_name:
            return (0, 0, 255)  # Red
        elif 'shoulder' in angle_name:
            return (255, 255, 0)  # Cyan
        elif 'ankle' in angle_name:
            return (255, 0, 255)  # Magenta
        elif 'foot' in angle_name:
            return (128, 128, 255)  # Light blue
        elif 'wrist' in angle_name:
            return (0, 255, 255)  # Yellow
        elif 'torso' in angle_name:
            return (128, 0, 128)  # Purple
        elif 'spine' in angle_name:
            return (255, 165, 0)  # Orange
        else:
            return (255, 255, 255)  # White

    def _get_status_color(self, status: str) -> Tuple[int, int, int]:
        """Return color for joint dots based on status."""
        if status == 'good':
            return (0, 255, 0)
        if status == 'warning':
            return (255, 255, 0)
        return (0, 0, 255)
    
    def _get_confidence_color(self, confidence: float) -> Tuple[int, int, int]:
        """Return a color for joint dots based on angle confidence."""
        if confidence >= 70.0:
            return (0, 255, 0)  # Green
        if confidence >= 50.0:
            return (255, 255, 0)  # Yellow
        return (0, 0, 255)  # Red
    
    def select_left_side_person(self, results, frame):
        """Select the person on the LEFT side (white outfit) specifically."""
        if not results.pose_landmarks:
            return None, 0
        
        landmarks = results.pose_landmarks
        
        # Calculate pose characteristics to identify the LEFT-side person
        if landmarks:
            # Get key landmarks for analysis
            nose = landmarks.landmark[0] if len(landmarks.landmark) > 0 else None
            left_shoulder = landmarks.landmark[11] if len(landmarks.landmark) > 11 else None
            right_shoulder = landmarks.landmark[12] if len(landmarks.landmark) > 12 else None
            left_hip = landmarks.landmark[23] if len(landmarks.landmark) > 23 else None
            right_hip = landmarks.landmark[24] if len(landmarks.landmark) > 24 else None
            
            if nose and left_shoulder and right_shoulder:
                # Calculate pose center position
                pose_center_x = (left_shoulder.x + right_shoulder.x) / 2
                
                # Calculate shoulder width (white-clad person should be larger)
                shoulder_width = abs(right_shoulder.x - left_shoulder.x)
                
                # Calculate average visibility of key landmarks
                key_landmarks = [0, 11, 12, 23, 24]  # nose, shoulders, hips
                total_visibility = 0
                visible_landmarks = 0
                
                for idx in key_landmarks:
                    if idx < len(landmarks.landmark):
                        landmark = landmarks.landmark[idx]
                        if hasattr(landmark, 'visibility'):
                            total_visibility += landmark.visibility
                            visible_landmarks += 1
                
                avg_visibility = total_visibility / visible_landmarks if visible_landmarks > 0 else 0
                
                # Score based on:
                # 1. Larger shoulder width (closer to camera)
                # 2. Higher visibility (better contrast)
                # 3. Pose centrality (optional tie-breaker)
                
                pose_score = (
                    shoulder_width * 1000 +  # Size factor
                    avg_visibility * 100 +   # Visibility factor
                    (1 - abs(pose_center_x - 0.5)) * 50    # Center position factor
                )
                
                # Store the best LEFT-side pose for consistent tracking
                if not hasattr(self, 'best_left_person_score'):
                    self.best_left_person_score = 0
                    self.best_left_person_landmarks = None
                
                if pose_score > self.best_left_person_score:
                    self.best_left_person_score = pose_score
                    self.best_left_person_landmarks = landmarks
                
                return landmarks, pose_score
        
        return None, 0
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float], Dict[str, Any]]:
        """Process a single frame and return analysis results."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        angles = {}
        analysis_info = {
            'stance': 'unknown',
            'errors': [],
            'warnings': [],
            'valid': False,
            'has_reference': False,
            'source': 'none',
            'accuracy': 0.0
        }
        
        if results.pose_landmarks:
            # Select ONLY the person on the LEFT side
            selected_landmarks, pose_score = self.select_left_side_person(results, frame)
            
            if selected_landmarks:
                angles = self.calculate_all_angles(selected_landmarks)
                analysis_info = self.analyze_angles(angles)
                analysis_info['joint_points'] = {
                    k: (float(coord[0]), float(coord[1]), float(coord[2])) if coord is not None else None
                    for k, coord in self.last_joint_centers.items()
                }
                frame = self.draw_pose_with_angles(frame, selected_landmarks, angles, analysis_info)
        
        self.last_analysis = analysis_info
        
        return frame, angles, analysis_info

class VideoDisplayWidget(QLabel):
    """Widget for displaying video frames with drag-and-drop support."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("""
            border: 3px dashed #ccc;
            background-color: #f8f8f8;
            border-radius: 10px;
        """)
        self.setAlignment(Qt.AlignCenter)
        self.setText("🎬 Drop video file here or click 'Upload Video'\n\nSupported formats: MP4, AVI, MOV, MKV")
        self.setAcceptDrops(True)
        self.parent_window = parent
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                event.acceptProposedAction()
                self.setStyleSheet("""
                    border: 3px dashed #4CAF50;
                    background-color: #e8f5e8;
                    border-radius: 10px;
                """)
            else:
                event.ignore()
        else:
            event.ignore()
    
    def dragLeaveEvent(self, event):
        """Handle drag leave event."""
        self.setStyleSheet("""
            border: 3px dashed #ccc;
            background-color: #f8f8f8;
            border-radius: 10px;
        """)
    
    def dropEvent(self, event: QDropEvent):
        """Handle drop event."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                video_path = urls[0].toLocalFile()
                if self.parent_window:
                    self.parent_window.load_video(video_path)
                event.acceptProposedAction()
        
        self.setStyleSheet("""
            border: 3px dashed #ccc;
            background-color: #f8f8f8;
            border-radius: 10px;
        """)
    
    def display_frame(self, frame: np.ndarray):
        """Display a frame in the widget."""
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(qt_image)
        self.setPixmap(pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

class AngleDisplayWidget(QWidget):
    """Widget for displaying angle measurements."""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Initialize the UI."""
        layout = QVBoxLayout()
        
        # Create group boxes for different body parts
        self.leg_group = self.create_angle_group("🦵 Leg Angles", 
                                                ['left_knee', 'right_knee', 'left_ankle', 'right_ankle',
                                                 'left_foot_angle', 'right_foot_angle'])
        self.arm_group = self.create_angle_group("💪 Arm Angles", 
                                                ['left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'])
        self.shoulder_group = self.create_angle_group("🏃 Shoulder Angles", 
                                                     ['left_shoulder', 'right_shoulder'])
        self.hip_group = self.create_angle_group("🏃 Hip Angles", 
                                                ['left_hip', 'right_hip'])
        self.torso_group = self.create_angle_group("🧍 Torso Angles", 
                                                  ['torso_angle', 'spine_alignment'])
        
        layout.addWidget(self.leg_group)
        layout.addWidget(self.arm_group)
        layout.addWidget(self.shoulder_group)
        layout.addWidget(self.hip_group)
        layout.addWidget(self.torso_group)
        
        self.setLayout(layout)
    
    def create_angle_group(self, title: str, angle_names: List[str]) -> QGroupBox:
        """Create a group box for angle display."""
        group = QGroupBox(title)
        layout = QGridLayout()
        
        self.angle_labels = {}
        for i, angle_name in enumerate(angle_names):
            label = QLabel(f"{angle_name.replace('_', ' ').title()}: --°")
            label.setStyleSheet("font-weight: bold; color: #2E8B57;")
            layout.addWidget(label, i // 2, i % 2)
            self.angle_labels[angle_name] = label
        
        group.setLayout(layout)
        return group
    
    def update_angles(self, angles: Dict[str, float]):
        """Update angle displays - ALWAYS show actual angle data."""
        for angle_name, label in self.angle_labels.items():
            if angle_name in angles and angles[angle_name] is not None and not np.isnan(angles[angle_name]):
                # Always display the actual angle value
                angle_value = angles[angle_name]
                label.setText(f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}°")
                label.setStyleSheet("font-weight: bold; color: #2E8B57; font-size: 11px;")
            else:
                label.setText(f"{angle_name.replace('_', ' ').title()}: --°")
                label.setStyleSheet("font-weight: bold; color: #808080; font-size: 11px;")

class ReferenceSkeletonWidget(QWidget):
    """Visual representation of learned angles."""

    def __init__(self, parent=None, width=360, height=560):
        super().__init__(parent)
        self.setMinimumSize(width, height)
        self.setMaximumHeight(height)
        self.angle_stats = {}
        self.stance_label = "En Garde"

        self.joint_positions = {
            'nose': QPointF(200, 40),
            'left_shoulder': QPointF(140, 120),
            'right_shoulder': QPointF(260, 120),
            'left_elbow': QPointF(110, 200),
            'right_elbow': QPointF(290, 200),
            'left_wrist': QPointF(90, 280),
            'right_wrist': QPointF(310, 280),
            'left_hip': QPointF(160, 220),
            'right_hip': QPointF(240, 220),
            'left_knee': QPointF(150, 320),
            'right_knee': QPointF(250, 320),
            'left_ankle': QPointF(140, 420),
            'right_ankle': QPointF(260, 420),
            'left_heel': QPointF(130, 450),
            'right_heel': QPointF(270, 450),
            'left_foot_index': QPointF(120, 480),
            'right_foot_index': QPointF(280, 480)
        }

        self.angle_positions = {
            'left_shoulder': QPointF(100, 80),
            'right_shoulder': QPointF(260, 80),
            'left_elbow': QPointF(60, 210),
            'right_elbow': QPointF(300, 210),
            'left_wrist': QPointF(30, 300),
            'right_wrist': QPointF(310, 300),
            'left_hip': QPointF(180, 220),
            'right_hip': QPointF(210, 220),
            'left_knee': QPointF(120, 360),
            'right_knee': QPointF(240, 360),
            'left_ankle': QPointF(100, 430),
            'right_ankle': QPointF(240, 430),
            'left_foot_angle': QPointF(50, 470),
            'right_foot_angle': QPointF(230, 470),
            'torso_angle': QPointF(180, 150),
            'spine_alignment': QPointF(180, 180)
        }

        self.bones = [
            ('nose', 'left_shoulder'),
            ('nose', 'right_shoulder'),
            ('left_shoulder', 'left_elbow'),
            ('right_shoulder', 'right_elbow'),
            ('left_elbow', 'left_wrist'),
            ('right_elbow', 'right_wrist'),
            ('left_shoulder', 'left_hip'),
            ('right_shoulder', 'right_hip'),
            ('left_hip', 'left_knee'),
            ('right_hip', 'right_knee'),
            ('left_knee', 'left_ankle'),
            ('right_knee', 'right_ankle'),
            ('left_ankle', 'left_heel'),
            ('right_ankle', 'right_heel'),
            ('left_ankle', 'left_foot_index'),
            ('right_ankle', 'right_foot_index')
        ]

    def set_angle_stats(self, stance_label: str, angle_stats: Dict[str, Dict[str, float]]):
        self.stance_label = stance_label or "Reference"
        self.angle_stats = angle_stats or {}
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(248, 248, 248))

        bone_pen = QPen(QColor(80, 80, 80), 3)
        painter.setPen(bone_pen)
        for start, end in self.bones:
            if start in self.joint_positions and end in self.joint_positions:
                painter.drawLine(self.joint_positions[start], self.joint_positions[end])

        joint_pen = QPen(QColor(40, 40, 40), 2)
        painter.setPen(joint_pen)
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        for joint in self.joint_positions.values():
            painter.drawEllipse(joint, 4, 4)

        title_font = QFont("Arial", 10, QFont.Bold)
        painter.setFont(title_font)
        painter.drawText(10, 20, f"{self.stance_label} Angle Ranges")

        text_font = QFont("Arial", 8)
        painter.setFont(text_font)
        painter.setPen(QPen(QColor(35, 35, 35), 1))
        if not self.angle_stats:
            painter.drawText(10, 50, "No reference data available yet.")
            return

        for angle_name, stats in self.angle_stats.items():
            if angle_name not in self.angle_positions:
                continue
            pos = self.angle_positions[angle_name]
            mean = stats.get('ideal_value', stats.get('mean', 0.0))
            min_val = stats.get('min_acceptable', stats.get('min', mean))
            max_val = stats.get('max_acceptable', stats.get('max', mean))
            text = f"{angle_name.replace('_', ' ').title()}:\n{mean:.1f}° ({min_val:.1f}°-{max_val:.1f}°)"
            rect = QRectF(pos.x(), pos.y(), 150, 36)
            painter.drawText(rect, Qt.AlignLeft | Qt.AlignTop, text)


class PoseAnalysisMainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.cap = None
        self.current_frame = 0
        self.total_frames = 0
        
        # Initialize reference angle analyzer FIRST
        self.reference_analyzer = ReferenceAngleAnalyzer()
        self.reference_analyzer.load_references('reference_angles.json')
        
        # Initialize pose analyzer with reference analyzer
        self.pose_analyzer = PoseAnalyzer(reference_analyzer=self.reference_analyzer)
        
        # Angle display (used by analysis worker) – keep even if not in layout
        self.angle_display = AngleDisplayWidget()
        
        self.analysis_worker = None
        self.analysis_data = []
        
        self.init_ui()
        self.setup_timer()
        self._try_load_last_reference()
    
    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Pose Analysis Studio - Qt5")
        self.setGeometry(100, 100, 1400, 900)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout with tabbed interface: Learning / Inference
        main_layout = QHBoxLayout()

        tab_widget = QTabWidget()

        # Inference tab: bout video analysis UI (previous main layout)
        inference_tab = QWidget()
        inference_layout = QHBoxLayout()

        video_panel = self.create_video_panel()
        error_panel = self.create_error_panel()

        inference_layout.addWidget(video_panel)
        inference_layout.addWidget(error_panel)
        inference_layout.setStretchFactor(video_panel, 3)
        inference_layout.setStretchFactor(error_panel, 1)

        inference_tab.setLayout(inference_layout)
        tab_widget.addTab(inference_tab, "Inference")

        # Learning tab: reference image / folder management
        learning_tab = self.create_learning_tab()
        tab_widget.addTab(learning_tab, "Learning")

        # Add analysis tab to expose full video statistics (used by update_analysis_text_from_data)
        analysis_tab = self.create_analysis_tab()
        tab_widget.addTab(analysis_tab, "📈 Analysis")

        main_layout.addWidget(tab_widget)
        central_widget.setLayout(main_layout)
        
        # Create menu bar
        self.create_menu_bar()
        
        # Create status bar
        self.statusBar().showMessage("Ready")
    
    def create_learning_tab(self) -> QWidget:
        """Create the learning tab for reference image-based learning."""
        panel = QWidget()
        layout = QVBoxLayout()

        self.learning_summary_texts = {}
        self.learning_skeleton_widgets = {}

        handedness_layout = QHBoxLayout()
        handedness_label = QLabel("Current handedness:")
        handedness_label.setStyleSheet("font-weight: bold;")
        handedness_layout.addWidget(handedness_label)
        
        self.left_handed_checkbox = QCheckBox("Left-Handed")
        self.right_handed_checkbox = QCheckBox("Right-Handed")
        self.left_handed_checkbox.stateChanged.connect(self.on_handedness_checkbox_changed)
        self.right_handed_checkbox.stateChanged.connect(self.on_handedness_checkbox_changed)
        handedness_layout.addWidget(self.left_handed_checkbox)
        handedness_layout.addWidget(self.right_handed_checkbox)
        handedness_layout.addStretch()
        layout.addLayout(handedness_layout)

        self.right_handed_checkbox.setChecked(True)
        self.pose_analyzer.set_handedness('right')

        self.reference_status_labels = {
            'left': {'en_garde': None, 'lunge': None},
            'right': {'en_garde': None, 'lunge': None}
        }

        self.learning_summary_texts = {}
        self.learning_skeleton_widgets = {}

        self.learning_hand_tabs = QTabWidget()
        self.learning_hand_tabs.currentChanged.connect(self.update_learning_visualization)
        left_panel = self.create_hand_learning_panel('left')
        right_panel = self.create_hand_learning_panel('right')
        self.learning_hand_tabs.addTab(left_panel, "Left-Handed")
        self.learning_hand_tabs.addTab(right_panel, "Right-Handed")
        layout.addWidget(self.learning_hand_tabs)

        stance_panel = QGroupBox("Visualize stance")
        stance_layout = QHBoxLayout()
        stance_label = QLabel("Learning stance:")
        stance_label.setStyleSheet("font-weight: bold;")
        stance_layout.addWidget(stance_label)
        self.learning_stance_selector = QComboBox()
        self.learning_stance_selector.addItem("En Garde", "en_garde")
        self.learning_stance_selector.addItem("Lunge", "lunge")
        self.learning_stance_selector.currentIndexChanged.connect(self.update_learning_visualization)
        stance_layout.addWidget(self.learning_stance_selector)
        stance_layout.addStretch()
        stance_panel.setLayout(stance_layout)
        layout.addWidget(stance_panel)

        load_layout = QHBoxLayout()
        update_analyzer_btn = QPushButton("Update Analyzer")
        update_analyzer_btn.clicked.connect(self.refresh_analyzer)
        save_reference_btn = QPushButton("Save Learned JSON")
        save_reference_btn.clicked.connect(self.save_learned_json)
        load_layout.addWidget(update_analyzer_btn)
        load_layout.addWidget(save_reference_btn)
        self.use_latest_analyzer_btn = QPushButton("Use Latest Analyzer")
        self.use_latest_analyzer_btn.clicked.connect(self.use_latest_analyzer)
        load_layout.addWidget(self.use_latest_analyzer_btn)
        load_layout.addStretch()
        layout.addLayout(load_layout)

        layout.addStretch()
        panel.setLayout(layout)
        self.update_learning_visualization()
        return panel

    def create_hand_learning_panel(self, handedness: str) -> QWidget:
        """Create the content pane for a specific handedness inside the learning tabs."""
        tab = QWidget()
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        content = QWidget()
        content_layout = QVBoxLayout()

        icon = "🖐️" if handedness == 'left' else "🤚"
        title = f"{icon} {handedness.title()}-Handed References"
        group = QGroupBox(title)
        group_layout = QVBoxLayout()

        config = {
            'en_garde': {
                'label': "En Garde",
                'image_color': '#1976D2' if handedness == 'left' else '#2196F3',
                'folder_color': '#1565C0' if handedness == 'left' else '#1976D2'
            },
            'lunge': {
                'label': "Lunge",
                'image_color': '#d84315' if handedness == 'left' else '#FF9800',
                'folder_color': '#bf360c' if handedness == 'left' else '#F57C00'
            }
        }

        for stance_key, meta in config.items():
            row_layout = QHBoxLayout()
            stance_label = QLabel(f"{meta['label']}:")
            stance_label.setStyleSheet("font-weight: bold;")
            row_layout.addWidget(stance_label)

            image_btn = QPushButton(f"Upload {meta['label']} Image")
            image_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {meta['image_color']};
                    color: white;
                    padding: 8px;
                    border-radius: 4px;
                }}
                QPushButton:hover {{
                    background-color: #000000;
                }}
            """)
            image_btn.clicked.connect(lambda _, h=handedness, s=stance_key: self.upload_reference_image(h, s))
            row_layout.addWidget(image_btn)

            folder_btn = QPushButton(f"Upload {meta['label']} Image Folder")
            folder_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: {meta['folder_color']};
                    color: white;
                    padding: 8px;
                    border-radius: 4px;
                }}
                QPushButton:hover {{
                    background-color: #000000;
                }}
            """)
            folder_btn.clicked.connect(
                lambda _, h=handedness, s=stance_key: self.upload_reference_folder(h, s)
            )
            row_layout.addWidget(folder_btn)

            status_label = QLabel("No reference")
            status_label.setStyleSheet("color: #999;")
            self.reference_status_labels[handedness][stance_key] = status_label
            row_layout.addWidget(status_label)
            row_layout.addStretch()
            group_layout.addLayout(row_layout)

        group.setLayout(group_layout)
        content_layout.addWidget(group)

        summary_group = QGroupBox("Reference Summary")
        summary_layout = QVBoxLayout()
        summary_text = QTextEdit()
        summary_text.setReadOnly(True)
        summary_text.setStyleSheet("""
            QTextEdit {
                background-color: #f8f8f8;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 8px;
                font-family: monospace;
                font-size: 11px;
            }
        """)
        summary_text.setText(self.reference_analyzer.get_summary())
        summary_layout.addWidget(summary_text)
        summary_group.setLayout(summary_layout)
        content_layout.addWidget(summary_group)
        self.learning_summary_texts[handedness] = summary_text

        skeleton_group = QGroupBox("Learned Skeleton Visualization")
        skeleton_layout = QVBoxLayout()
        skeleton_scroll = QScrollArea()
        skeleton_scroll.setWidgetResizable(True)
        skeleton_scroll.setMinimumHeight(420)
        skeleton_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        skeleton_widget = ReferenceSkeletonWidget(width=360, height=560)
        skeleton_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        skeleton_scroll.setWidget(skeleton_widget)
        skeleton_layout.addWidget(skeleton_scroll)
        skeleton_group.setLayout(skeleton_layout)
        content_layout.addWidget(skeleton_group)
        self.learning_skeleton_widgets[handedness] = skeleton_widget

        content_layout.addStretch()
        content.setLayout(content_layout)
        scroll_area.setWidget(content)

        layout = QVBoxLayout()
        layout.addWidget(scroll_area)
        tab.setLayout(layout)
        return tab

    def create_video_panel(self) -> QWidget:
        """Create the inference video display panel."""
        panel = QWidget()
        layout = QVBoxLayout()

        # MAIN VIDEO SECTION
        # Video upload section
        upload_layout = QHBoxLayout()
        
        self.upload_button = QPushButton("📁 Upload Bout Video to Analyze")
        self.upload_button.clicked.connect(self.open_video)
        self.upload_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        upload_layout.addWidget(self.upload_button)
        
        self.video_info_label = QLabel("No video loaded")
        self.video_info_label.setStyleSheet("color: #666; font-style: italic;")
        upload_layout.addWidget(self.video_info_label)
        
        upload_layout.addStretch()
        layout.addLayout(upload_layout)
        
        # Video display
        self.video_display = VideoDisplayWidget(self)
        layout.addWidget(self.video_display)
        
        # Video controls
        controls_layout = QHBoxLayout()
        
        # Frame navigation buttons
        self.frame_back_10_btn = QPushButton("⏪ -10")
        self.frame_back_10_btn.clicked.connect(lambda: self.navigate_frames(-10))
        self.frame_back_10_btn.setEnabled(False)
        self.frame_back_10_btn.setToolTip("Go back 10 frames")
        controls_layout.addWidget(self.frame_back_10_btn)
        
        self.frame_back_1_btn = QPushButton("⏮ -1")
        self.frame_back_1_btn.clicked.connect(lambda: self.navigate_frames(-1))
        self.frame_back_1_btn.setEnabled(False)
        self.frame_back_1_btn.setToolTip("Go back 1 frame")
        controls_layout.addWidget(self.frame_back_1_btn)
        
        self.play_button = QPushButton("▶️ Play")
        self.play_button.clicked.connect(self.toggle_playback)
        self.play_button.setEnabled(False)
        controls_layout.addWidget(self.play_button)
        
        self.stop_button = QPushButton("⏹️ Stop")
        self.stop_button.clicked.connect(self.stop_playback)
        self.stop_button.setEnabled(False)
        controls_layout.addWidget(self.stop_button)
        
        self.frame_forward_1_btn = QPushButton("⏭ +1")
        self.frame_forward_1_btn.clicked.connect(lambda: self.navigate_frames(1))
        self.frame_forward_1_btn.setEnabled(False)
        self.frame_forward_1_btn.setToolTip("Go forward 1 frame")
        controls_layout.addWidget(self.frame_forward_1_btn)
        
        self.frame_forward_10_btn = QPushButton("⏩ +10")
        self.frame_forward_10_btn.clicked.connect(lambda: self.navigate_frames(10))
        self.frame_forward_10_btn.setEnabled(False)
        self.frame_forward_10_btn.setToolTip("Go forward 10 frames")
        controls_layout.addWidget(self.frame_forward_10_btn)
        
        # Frame slider
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self.on_frame_changed)
        self.frame_slider.setEnabled(False)
        controls_layout.addWidget(self.frame_slider)
        
        # Frame info
        self.frame_label = QLabel("Frame: 0 / 0")
        controls_layout.addWidget(self.frame_label)
        
        layout.addLayout(controls_layout)
        
        # Analysis controls
        analysis_layout = QHBoxLayout()
        
        self.analyze_button = QPushButton("🔍 Analyze Current Frame")
        self.analyze_button.clicked.connect(self.analyze_current_frame)
        self.analyze_button.setEnabled(False)
        analysis_layout.addWidget(self.analyze_button)
        
        self.analyze_all_button = QPushButton("📊 Analyze Full Video")
        self.analyze_all_button.clicked.connect(self.analyze_full_video)
        self.analyze_all_button.setEnabled(False)
        analysis_layout.addWidget(self.analyze_all_button)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        analysis_layout.addWidget(self.progress_bar)
        
        layout.addLayout(analysis_layout)

        # Reference confidence scale slider
        scale_layout = QHBoxLayout()
        scale_label = QLabel("Reference Confidence Scale:")
        scale_layout.addWidget(scale_label)
        self.reference_confidence_slider = QSlider(Qt.Horizontal)
        self.reference_confidence_slider.setRange(0, 100)
        self.reference_confidence_slider.setValue(100)
        self.reference_confidence_slider.setTickInterval(10)
        self.reference_confidence_slider.setTickPosition(QSlider.TicksBelow)
        scale_layout.addWidget(self.reference_confidence_slider)
        self.reference_confidence_value_label = QLabel("100%")
        scale_layout.addWidget(self.reference_confidence_value_label)
        self.reference_confidence_slider.valueChanged.connect(self._on_reference_slider_changed)
        layout.addLayout(scale_layout)
        
        # Real-time analysis toggle
        realtime_layout = QHBoxLayout()
        
        self.realtime_checkbox = QCheckBox("🔄 Real-time Analysis (Show skeleton while playing)")
        self.realtime_checkbox.setChecked(True)
        self.realtime_checkbox.setEnabled(False)
        realtime_layout.addWidget(self.realtime_checkbox)
        
        realtime_layout.addStretch()
        layout.addLayout(realtime_layout)
        
        panel.setLayout(layout)
        return panel
    
    def create_error_panel(self) -> QWidget:
        """Create the error list panel on the right side."""
        panel = QWidget()
        layout = QVBoxLayout()

        header_layout = QHBoxLayout()
        load_json_btn = QPushButton("Load Reference JSON")
        load_json_btn.clicked.connect(self.load_reference_json_inference)
        header_layout.addWidget(load_json_btn)

        header_layout.addWidget(QLabel("Handedness:"))
        self.inference_handedness_selector = QComboBox()
        self.inference_handedness_selector.addItem("Right-Handed", "right")
        self.inference_handedness_selector.addItem("Left-Handed", "left")
        self.inference_handedness_selector.currentIndexChanged.connect(self.update_inference_visualization)
        self.inference_handedness_selector.currentIndexChanged.connect(self._on_inference_handedness_changed)
        header_layout.addWidget(self.inference_handedness_selector)

        header_layout.addWidget(QLabel("Stance:"))
        self.inference_stance_selector = QComboBox()
        self.inference_stance_selector.addItem("En Garde", "en_garde")
        self.inference_stance_selector.addItem("Lunge", "lunge")
        self.inference_stance_selector.currentIndexChanged.connect(self.update_inference_visualization)
        header_layout.addWidget(self.inference_stance_selector)

        header_layout.addStretch()
        layout.addLayout(header_layout)

        status_layout = QHBoxLayout()
        status_layout.addWidget(QLabel("Loaded JSON:"))
        self.inference_json_status_label = QLabel("None")
        status_layout.addWidget(self.inference_json_status_label)
        status_layout.addStretch()
        layout.addLayout(status_layout)

        skeleton_group = QGroupBox("Loaded Reference Skeleton")
        skeleton_layout = QVBoxLayout()
        skeleton_scroll = QScrollArea()
        skeleton_scroll.setWidgetResizable(True)
        skeleton_scroll.setMinimumHeight(240)
        skeleton_scroll.setMaximumHeight(360)
        skeleton_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.inference_skeleton_widget = ReferenceSkeletonWidget(width=320, height=560)
        self.inference_skeleton_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        skeleton_scroll.setWidget(self.inference_skeleton_widget)
        skeleton_layout.addWidget(skeleton_scroll)
        skeleton_group.setLayout(skeleton_layout)
        layout.addWidget(skeleton_group)

        angle_group = QGroupBox("Learned Angles")
        angle_layout = QVBoxLayout()
        self.inference_angle_list = QTextEdit()
        self.inference_angle_list.setReadOnly(True)
        self.inference_angle_list.setStyleSheet("""
            QTextEdit {
                background-color: #f8f8f8;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 6px;
                font-family: monospace;
                font-size: 11px;
            }
        """)
        angle_layout.addWidget(self.inference_angle_list)
        angle_group.setLayout(angle_layout)
        layout.addWidget(angle_group)

        title = QLabel("⚠️ Angle Errors")
        title.setStyleSheet("font-size: 16px; font-weight: bold; padding: 10px;")
        layout.addWidget(title)

        self.error_list = QTextEdit()
        self.error_list.setReadOnly(True)
        self.error_list.setMaximumWidth(350)
        self.error_list.setMinimumWidth(300)
        self.error_list.setStyleSheet("""
            QTextEdit {
                background-color: #f8f8f8;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 10px;
                font-family: monospace;
                font-size: 12px;
            }
        """)
        self.error_list.setText("No errors detected.\n\nLoad a video and analyze a frame to see angle errors here.")
        layout.addWidget(self.error_list)

        layout.addStretch()
        panel.setLayout(layout)
        self.update_inference_visualization()
        return panel
    
    def create_control_panel(self) -> QWidget:
        """Create the control panel."""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # Angle display tab
        self.angle_display = AngleDisplayWidget()
        tab_widget.addTab(self.angle_display, "📊 Angles")
        
        # Settings tab
        settings_tab = self.create_settings_tab()
        tab_widget.addTab(settings_tab, "⚙️ Settings")
        
        # Analysis tab
        analysis_tab = self.create_analysis_tab()
        tab_widget.addTab(analysis_tab, "📈 Analysis")
        
        layout.addWidget(tab_widget)
        panel.setLayout(layout)
        return panel
    
    def create_settings_tab(self) -> QWidget:
        """Create the settings tab."""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Detection settings
        detection_group = QGroupBox("Detection Settings")
        detection_layout = QGridLayout()
        
        # Model complexity
        detection_layout.addWidget(QLabel("Model Complexity:"), 0, 0)
        self.model_complexity = QComboBox()
        self.model_complexity.addItems(["0 (Fast)", "1 (Balanced)", "2 (Accurate)"])
        self.model_complexity.setCurrentIndex(1)
        self.model_complexity.currentIndexChanged.connect(self.update_pose_analyzer)
        detection_layout.addWidget(self.model_complexity, 0, 1)
        
        # Detection confidence
        detection_layout.addWidget(QLabel("Detection Confidence:"), 1, 0)
        self.detection_confidence = QDoubleSpinBox()
        self.detection_confidence.setRange(0.0, 1.0)
        self.detection_confidence.setSingleStep(0.1)
        self.detection_confidence.setValue(0.5)
        self.detection_confidence.valueChanged.connect(self.update_pose_analyzer)
        detection_layout.addWidget(self.detection_confidence, 1, 1)
        
        # Tracking confidence
        detection_layout.addWidget(QLabel("Tracking Confidence:"), 2, 0)
        self.tracking_confidence = QDoubleSpinBox()
        self.tracking_confidence.setRange(0.0, 1.0)
        self.tracking_confidence.setSingleStep(0.1)
        self.tracking_confidence.setValue(0.5)
        self.tracking_confidence.valueChanged.connect(self.update_pose_analyzer)
        detection_layout.addWidget(self.tracking_confidence, 2, 1)

        detection_group.setLayout(detection_layout)
        layout.addWidget(detection_group)
        
        # Video settings
        video_group = QGroupBox("Video Settings")
        video_layout = QGridLayout()
        
        # Playback speed
        video_layout.addWidget(QLabel("Playback Speed:"), 0, 0)
        self.playback_speed = QDoubleSpinBox()
        self.playback_speed.setRange(0.1, 5.0)
        self.playback_speed.setSingleStep(0.1)
        self.playback_speed.setValue(1.0)
        video_layout.addWidget(self.playback_speed, 0, 1)
        
        video_group.setLayout(video_layout)
        layout.addWidget(video_group)
        
        layout.addStretch()
        tab.setLayout(layout)
        return tab
    
    def create_analysis_tab(self) -> QWidget:
        """Create the analysis tab."""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Analysis results
        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        layout.addWidget(self.analysis_text)
        
        # Export buttons
        export_layout = QHBoxLayout()
        
        self.export_csv_button = QPushButton("📄 Export CSV")
        self.export_csv_button.clicked.connect(self.export_csv)
        export_layout.addWidget(self.export_csv_button)
        
        self.export_json_button = QPushButton("📄 Export JSON")
        self.export_json_button.clicked.connect(self.export_json)
        export_layout.addWidget(self.export_json_button)
        
        layout.addLayout(export_layout)
        tab.setLayout(layout)
        return tab
    
    def create_menu_bar(self):
        """Create the menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        
        open_action = file_menu.addAction('Open Video')
        open_action.triggered.connect(self.open_video)
        
        file_menu.addSeparator()
        
        exit_action = file_menu.addAction('Exit')
        exit_action.triggered.connect(self.close)
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        
        about_action = help_menu.addAction('About')
        about_action.triggered.connect(self.show_about)
    
    def setup_timer(self):
        """Setup the video playback timer."""
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.is_playing = False
    
    def on_handedness_checkbox_changed(self):
        """Handle handedness selection changes."""
        sender = self.sender()
        if sender == self.left_handed_checkbox and self.left_handed_checkbox.isChecked():
            self.right_handed_checkbox.blockSignals(True)
            self.right_handed_checkbox.setChecked(False)
            self.right_handed_checkbox.blockSignals(False)
            self.pose_analyzer.set_handedness('left')
            self.statusBar().showMessage("Handedness set to LEFT")
        elif sender == self.right_handed_checkbox and self.right_handed_checkbox.isChecked():
            self.left_handed_checkbox.blockSignals(True)
            self.left_handed_checkbox.setChecked(False)
            self.left_handed_checkbox.blockSignals(False)
            self.pose_analyzer.set_handedness('right')
            self.statusBar().showMessage("Handedness set to RIGHT")
        
        # Ensure at least one option is active
        if not self.left_handed_checkbox.isChecked() and not self.right_handed_checkbox.isChecked():
            self.right_handed_checkbox.blockSignals(True)
            self.right_handed_checkbox.setChecked(True)
            self.right_handed_checkbox.blockSignals(False)
            self.pose_analyzer.set_handedness('right')
        
        if hasattr(self, 'error_list'):
            self.update_error_list(self.pose_analyzer.last_analysis)
        if hasattr(self, 'learning_stance_selector'):
            self.update_learning_visualization()

        if hasattr(self, 'learning_hand_tabs'):
            target_index = 0 if self.left_handed_checkbox.isChecked() else 1
            self.learning_hand_tabs.blockSignals(True)
            self.learning_hand_tabs.setCurrentIndex(target_index)
            self.learning_hand_tabs.blockSignals(False)
    
    def upload_reference_image(self, handedness: str, stance: str):
        """Upload a single reference image for the specified handedness and stance."""
        handedness_norm = 'Left' if handedness.lower().startswith('l') else 'Right'
        stance_title = "En Garde" if stance == 'en_garde' else "Lunge"
        title = f"Select {handedness_norm} {stance_title} Reference Image"
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, title, "", 
            "Image Files (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;"
            "JPEG (*.jpg *.jpeg);;"
            "PNG (*.png);;"
            "All Files (*)"
        )
        
        if not file_path:
            return
        
        # Always treat as image-based learning
        is_image = True
        
        self.statusBar().showMessage(f"Processing {handedness_norm.lower()} {stance_title.lower()} reference...")
        QApplication.processEvents()
        
        try:
            if stance == 'en_garde':
                stats = self.reference_analyzer.add_en_garde_reference(
                    file_path, self.pose_analyzer, handedness=handedness, is_image=is_image
                )
            else:
                stats = self.reference_analyzer.add_lunge_reference(
                    file_path, self.pose_analyzer, handedness=handedness, is_image=is_image
                )
            
            status_label = self.reference_status_labels[handedness.lower()]['en_garde' if stance == 'en_garde' else 'lunge']
            
            if stats and len(stats) > 0:
                file_name = os.path.basename(file_path)
                status_label.setText(f"✅ {file_name}")
                status_label.setStyleSheet("color: #2E8B57; font-weight: bold;")
                
                self.reference_analyzer.save_references('reference_angles.json')
                self.statusBar().showMessage(f"✅ {handedness_norm} {stance_title} reference added successfully!")
                
                QMessageBox.information(
                    self,
                    "Success",
                    f"{handedness_norm} {stance_title} reference image analyzed!\n"
                    f"Extracted {len(stats)} angles from the image."
                )
                self.on_reference_data_changed()
            else:
                QMessageBox.warning(
                    self,
                    "Warning",
                    "Could not detect pose or calculate angles from the selected file.\n\n"
                    "Please ensure the reference clearly shows the fencer in the desired stance."
                )
                status_label.setText("⚠️ Invalid reference")
                status_label.setStyleSheet("color: #d32f2f; font-weight: bold;")
                self.statusBar().showMessage("Reference processing failed.")
                    
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to process reference:\n{str(e)}")
            self.statusBar().showMessage("Error processing reference")

    def upload_reference_folder(self, handedness: str, stance: str):
        """Upload a folder of reference images for the specified handedness and stance."""
        handedness_norm = 'Left' if handedness.lower().startswith('l') else 'Right'
        stance_title = "En Garde" if stance == 'en_garde' else "Lunge"
        title = f"Select {handedness_norm} {stance_title} Reference Image Folder"

        folder_path = QFileDialog.getExistingDirectory(self, title, "")
        if not folder_path:
            return

        # Supported image extensions
        valid_image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp']

        image_files = []
        try:
            for name in os.listdir(folder_path):
                file_path = os.path.join(folder_path, name)
                if not os.path.isfile(file_path):
                    continue
                ext = os.path.splitext(file_path)[1].lower()
                if ext in valid_image_extensions:
                    image_files.append(file_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to read folder:\n{str(e)}")
            return

        if not image_files:
            QMessageBox.warning(
                self,
                "No Images Found",
                "No supported image files were found in the selected folder.\n\n"
                "Supported formats: " + ", ".join(valid_image_extensions)
            )
            return

        self.statusBar().showMessage(
            f"Processing {len(image_files)} {handedness_norm.lower()} {stance_title.lower()} reference images..."
        )
        QApplication.processEvents()

        successful = 0
        for img_path in image_files:
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            try:
                if stance == 'en_garde':
                    stats = self.reference_analyzer.add_en_garde_reference(
                        img_path, self.pose_analyzer, handedness=handedness, is_image=True
                    )
                else:
                    stats = self.reference_analyzer.add_lunge_reference(
                        img_path, self.pose_analyzer, handedness=handedness, is_image=True
                    )
                if stats:
                    successful += 1
            except Exception:
                # Skip problematic images but continue
                continue

        status_label = self.reference_status_labels[handedness.lower()]['en_garde' if stance == 'en_garde' else 'lunge']

        if successful > 0:
            self.reference_analyzer.save_references('reference_angles.json')
            status_label.setText(f"✅ {successful} images from folder")
            status_label.setStyleSheet("color: #2E8B57; font-weight: bold;")
            self.statusBar().showMessage(
                f"✅ Added {successful} {handedness_norm.lower()} {stance_title.lower()} reference images."
            )
            QMessageBox.information(
                self,
                "Success",
                f"{handedness_norm} {stance_title} reference image folder processed!\n"
                f"Successfully used {successful} image(s) from the folder."
            )
            self.on_reference_data_changed()
        else:
            status_label.setText("⚠️ Invalid references")
            status_label.setStyleSheet("color: #d32f2f; font-weight: bold;")
            self.statusBar().showMessage("No valid reference images were found in this folder.")
            QMessageBox.warning(
                self,
                "Warning",
                "Could not detect pose or calculate angles from any image in the selected folder.\n\n"
                "Please ensure the images clearly show the fencer in the desired stance."
            )
    
    def load_reference_json_inference(self):
        """Load reference data from an existing JSON file (inference view)."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Reference JSON", "", "JSON Files (*.json);;All Files (*)"
        )
        if not file_path:
            return

        self._apply_reference_file(file_path, show_messages=True)

    def _apply_reference_file(self, file_path: str, show_messages: bool = True) -> bool:
        """Load references from a known path and persist it for future runs."""
        try:
            if not self.reference_analyzer.load_references(file_path):
                if show_messages:
                    QMessageBox.warning(
                    self,
                    "Warning",
                    "Selected file did not contain valid reference data."
                )
                return False
        except Exception as exc:
            if show_messages:
                QMessageBox.critical(self, "Error", f"Failed to load reference data:\n{str(exc)}")
            return False

        self.reference_analyzer.save_references('reference_angles.json')
        self.statusBar().showMessage(f"✅ Loaded references from {os.path.basename(file_path)}")

        if hasattr(self, 'inference_json_status_label'):
            self.inference_json_status_label.setText(os.path.basename(file_path))

        self.on_reference_data_changed()
        self._save_last_reference_path(file_path)
        return True

    def use_latest_analyzer(self):
        """Reload the most recently saved analyzer (reference JSON)."""
        path = self._load_last_reference_path()
        if not path:
            path = os.path.join(os.getcwd(), 'reference_angles.json')
        if not os.path.exists(path):
            QMessageBox.warning(
                self,
                "Analyzer Not Found",
                "No saved analyzer JSON was found. Learn or upload a reference first."
            )
            return

        if self._apply_reference_file(path, show_messages=False):
            self.statusBar().showMessage(f"✅ Reloaded analyzer from {os.path.basename(path)}")
            QMessageBox.information(
                self,
                "Analyzer Loaded",
                f"Loaded the most recent analyzer data ({os.path.basename(path)})."
            )

    def _save_last_reference_path(self, path: str):
        """Persist the most recently loaded reference file path."""
        try:
            with open(LAST_REFERENCE_PATH_STORE, 'w') as fh:
                json.dump({'last_reference_path': path}, fh)
        except Exception:
            pass

    def _load_last_reference_path(self) -> Optional[str]:
        """Return the last loaded reference file path if it still exists."""
        if not os.path.exists(LAST_REFERENCE_PATH_STORE):
            return None
        try:
            with open(LAST_REFERENCE_PATH_STORE, 'r') as fh:
                payload = json.load(fh)
            path = payload.get('last_reference_path')
            if isinstance(path, str):
                return path
        except Exception:
            pass
        return None

    def _try_load_last_reference(self):
        """Load the most recently used reference JSON without user interaction."""
        last_path = self._load_last_reference_path()
        if last_path and os.path.exists(last_path):
            self._apply_reference_file(last_path, show_messages=False)

    def refresh_analyzer(self):
        """Rebuild the analyzer using stored reference data."""
        self.reference_analyzer.refresh_ideals()
        self.reference_analyzer.save_references('reference_angles.json')
        self.statusBar().showMessage("✅ Reference analyzer updated with the latest data")
        self.on_reference_data_changed()

    def save_learned_json(self):
        """Save the learned reference JSON into a chosen folder."""
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select folder to save learned JSON", ""
        )
        if not folder_path:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name = f"reference_angles_{timestamp}.json"
        dest_path = os.path.join(folder_path, file_name)

        try:
            self.reference_analyzer.save_references(dest_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save learned JSON:\n{str(e)}")
            return

        QMessageBox.information(
            self,
            "Saved",
            f"Learned reference JSON saved to:\n{dest_path}"
        )

    def _format_angle_text(self, angles: Dict[str, float]) -> str:
        if not angles:
            return "No pose detected."
        lines = []
        for angle_name, value in sorted(angles.items()):
            if value is None or np.isnan(value):
                continue
            lines.append(f"{angle_name.replace('_', ' ').title()}: {value:.1f}°")
        return "\n".join(lines) if lines else "No valid angles."

    def on_reference_data_changed(self):
        """Refresh learning and inference visuals after references change."""
        self.update_learning_visualization()
        self.update_inference_visualization()

    def update_learning_visualization(self):
        """Update the skeleton visualization and summary for the current stance."""
        if not hasattr(self, 'learning_stance_selector'):
            return

        if not self.learning_skeleton_widgets:
            return

        stance = self.learning_stance_selector.currentData()
        stance_label = self.learning_stance_selector.currentText()

        for hand, widget in self.learning_skeleton_widgets.items():
            ideal_angles = self.reference_analyzer.get_ideal_angles(stance, hand)
            widget.set_angle_stats(f"{hand.title()} {stance_label}", ideal_angles)

        summary = self.reference_analyzer.get_summary()
        for text_widget in self.learning_summary_texts.values():
            text_widget.setText(summary)

    def update_inference_visualization(self):
        """Update the inference skeleton visual whenever references or selectors change."""
        if not hasattr(self, 'inference_skeleton_widget'):
            return
        if not hasattr(self, 'inference_stance_selector') or not hasattr(self, 'inference_handedness_selector'):
            return

        stance = self.inference_stance_selector.currentData()
        stance_label = self.inference_stance_selector.currentText()
        handedness = self.inference_handedness_selector.currentData()
        ideal_angles = self.reference_analyzer.get_ideal_angles(stance, handedness)
        label = f"{handedness.title()} {stance_label}"
        self.inference_skeleton_widget.set_angle_stats(label, ideal_angles)

        if hasattr(self, 'inference_angle_list'):
            lines = []
            for angle_name, stats in ideal_angles.items():
                mean = stats.get('ideal_value', stats.get('mean', 0.0))
                min_val = stats.get('min_acceptable', stats.get('min', mean))
                max_val = stats.get('max_acceptable', stats.get('max', mean))
                lines.append(f"{angle_name.replace('_', ' ').title()}: {mean:.1f}° [{min_val:.1f}°-{max_val:.1f}°]")
            self.inference_angle_list.setText("\n".join(lines) if lines else "No learned angles yet.")

    def _on_inference_handedness_changed(self, index: int):
        """Keep the learning tab synchronized with the inference-handedness selector."""
        handedness = self.inference_handedness_selector.itemData(index)
        target = 'left' if str(handedness).lower().startswith('l') else 'right'
        if hasattr(self, 'left_handed_checkbox') and hasattr(self, 'right_handed_checkbox'):
            self.left_handed_checkbox.blockSignals(True)
            self.right_handed_checkbox.blockSignals(True)
            self.left_handed_checkbox.setChecked(target == 'left')
            self.right_handed_checkbox.setChecked(target == 'right')
            self.left_handed_checkbox.blockSignals(False)
            self.right_handed_checkbox.blockSignals(False)
            self.on_handedness_checkbox_changed()
        if hasattr(self, 'learning_hand_tabs'):
            target_index = 0 if target == 'left' else 1
            self.learning_hand_tabs.blockSignals(True)
            self.learning_hand_tabs.setCurrentIndex(target_index)
            self.learning_hand_tabs.blockSignals(False)
    
    def open_video(self):
        """Open a bout video file for analysis."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Bout Video to Analyze", "", 
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm);;"
            "MP4 Files (*.mp4);;"
            "AVI Files (*.avi);;"
            "MOV Files (*.mov);;"
            "MKV Files (*.mkv);;"
            "All Files (*)"
        )
        
        if file_path:
            self.load_video(file_path)
    
    def load_video(self, video_path: str):
        """Load a video file."""
        try:
            # Check if file exists
            if not os.path.exists(video_path):
                QMessageBox.critical(self, "Error", f"Video file not found:\n{video_path}")
                return
            
            # Check file extension
            valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
            file_ext = os.path.splitext(video_path)[1].lower()
            if file_ext not in valid_extensions:
                QMessageBox.warning(self, "Warning", 
                    f"Unsupported video format: {file_ext}\n"
                    f"Supported formats: {', '.join(valid_extensions)}")
                return
            
            self.video_path = video_path
            self.cap = cv2.VideoCapture(video_path)
            
            if not self.cap.isOpened():
                QMessageBox.critical(self, "Error", 
                    f"Could not open video file:\n{video_path}\n\n"
                    "Please ensure the file is not corrupted and the format is supported.")
                return
                
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error loading video: {str(e)}")
            return
        
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.current_frame = 0
        
        # Update UI
        self.frame_slider.setMaximum(self.total_frames - 1)
        self.frame_slider.setValue(0)
        self.update_frame_info()
        
        # Enable controls
        self.play_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self.frame_slider.setEnabled(True)
        self.frame_back_10_btn.setEnabled(True)
        self.frame_back_1_btn.setEnabled(True)
        self.frame_forward_1_btn.setEnabled(True)
        self.frame_forward_10_btn.setEnabled(True)
        self.analyze_button.setEnabled(True)
        self.analyze_all_button.setEnabled(True)
        self.realtime_checkbox.setEnabled(True)
        
        # Load first frame
        self.load_frame(0)
        
        # Update video info
        video_name = os.path.basename(video_path)
        video_size = f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        self.video_info_label.setText(f"📹 {video_name} ({video_size}, {self.fps:.1f} FPS)")
        self.video_info_label.setStyleSheet("color: #2E8B57; font-weight: bold;")
        
        self.statusBar().showMessage(f"Loaded: {video_name}")
    
    def load_frame(self, frame_number: int):
        """Load a specific frame."""
        if self.cap is None:
            return
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        
        if ret:
            self.current_frame = frame_number
            self.frame_slider.setValue(frame_number)
            self.update_frame_info()
            
            # Process frame for pose analysis
            processed_frame, angles, analysis_info = self.pose_analyzer.process_frame(frame)
            
            # Display frame
            self.video_display.display_frame(processed_frame)
            
            # Update error list
            self.update_error_list(analysis_info)
    
    def on_frame_changed(self, value):
        """Handle frame slider change."""
        if not self.is_playing:
            self.load_frame(value)
    
    def update_frame_info(self):
        """Update frame information display."""
        self.frame_label.setText(f"Frame: {self.current_frame} / {self.total_frames}")
    
    def _on_reference_slider_changed(self, value: int):
        if hasattr(self, 'reference_confidence_value_label'):
            self.reference_confidence_value_label.setText(f"{value}%")

    def _apply_reference_confidence(self, analysis_info: Dict[str, Any]):
        if not analysis_info:
            return
        AE = analysis_info.get('en_accuracy', 0.0)
        AL = analysis_info.get('lu_accuracy', 0.0)
        raw_diff = abs(AL - AE)
        slider_value = self.reference_confidence_slider.value() if hasattr(self, 'reference_confidence_slider') else 0.0
        threshold_scale = slider_value / 12.7 if 12.7 else 0.0
        score = min(100.0, threshold_scale * raw_diff)
        stance = analysis_info.get('stance', 'unknown')
        analysis_info['stance_confidence'] = {
            'final': score,
            'winner': stance,
            'delta': raw_diff,
            'en_garde': score if stance == 'en_garde' else 0.0,
            'lunge': score if stance == 'lunge' else 0.0
        }

    def update_error_list(self, analysis_info: Dict[str, Any]):
        """Update the error list panel with current frame's analysis results."""
        self._apply_reference_confidence(analysis_info)
        if not analysis_info:
            self.error_list.setText("No pose detected.\n\nMake sure a person is visible in the frame.")
            return
        
        stance = analysis_info.get('stance', 'unknown')
        errors = analysis_info.get('errors', [])
        warnings = analysis_info.get('warnings', [])
        has_reference = analysis_info.get('has_reference', False)
        source = analysis_info.get('source', 'none')
        
        stance_title = " ".join(word.capitalize() for word in stance.split("_")) if stance != 'unknown' else "Unknown"
        handedness = analysis_info.get('handedness', self.pose_analyzer.current_handedness)
        handedness_title = "Left" if str(handedness).lower().startswith('l') else "Right"
        text_lines = [
            "Feedback:",
            f"Stance: {stance_title}",
            f"Handedness: {handedness_title}"
        ]
        
        accuracy = analysis_info.get('accuracy')
        if analysis_info.get('has_reference') and accuracy:
            text_lines.append(f"Reference match accuracy: {accuracy:.0f}%")
        confidence_info = analysis_info.get('stance_confidence', {})
        winner = confidence_info.get('winner')
        final_conf = confidence_info.get('final')
        if winner and final_conf is not None:
            text_lines.append(f"Stance confidence: {final_conf:.1f}%")
        
        # Check if we have reference data
        if source == 'no_reference' or (stance in ['en_garde', 'lunge'] and not has_reference):
            text_lines.append("")
            text_lines.append("⚠️ No reference data available")
            text_lines.append("")
            text_lines.append("Please upload reference videos for:")
            if stance == 'en_garde':
                text_lines.append(f"  • {stance_title} ({handedness_title}-handed)")
            elif stance == 'lunge':
                text_lines.append(f"  • {stance_title} ({handedness_title}-handed)")
            else:
                text_lines.append(f"  • En Garde ({handedness_title}-handed)")
                text_lines.append(f"  • Lunge ({handedness_title}-handed)")
            text_lines.append("")
            text_lines.append("The system will learn angles from your uploaded videos.")
            self.error_list.setText("\n".join(text_lines))
            return
        
        if stance == 'unknown' and not errors and not warnings:
            if source == 'no_reference':
                text_lines.append("")
                text_lines.append("⚠️ No reference data available")
                text_lines.append("")
                text_lines.append("Upload reference videos to enable analysis.")
                self.error_list.setText("\n".join(text_lines))
            else:
                self.error_list.setText("No pose detected.\n\nMake sure a person is visible in the frame.")
            return
        
        if stance not in ['en_garde', 'lunge']:
            text_lines.append("")
            text_lines.append("⚠️ No reference data for detected stance")
            text_lines.append("")
            text_lines.append("Upload reference videos for en garde and/or lunge positions.")
            self.error_list.setText("\n".join(text_lines))
            return
        
        if errors:
            text_lines.append("")
            text_lines.append("🔴 Errors:")
            text_lines.append("-" * 30)
            for err in errors:
                angle_name = err.get('angle', '').replace('_', ' ').title()
                deviation = abs(err.get('deviation', 0.0) or 0.0)
                current = err.get('current')
                target = err.get('target')
                expected_min = err.get('expected_min')
                expected_max = err.get('expected_max')
                message = err.get('message', '')
                
                line = f"• {angle_name}: {deviation:.1f}° off"
                if current is not None:
                    line += f" (current {current:.1f}°"
                    if target is not None:
                        line += f", ideal {target:.1f}°"
                    elif expected_min is not None and expected_max is not None:
                        line += f", target {expected_min:.1f}-{expected_max:.1f}°"
                    line += ")"
                text_lines.append(line)
                if message:
                    text_lines.append(f"    {message}")
                tip = err.get('feedback')
                if tip:
                    text_lines.append(f"    Tip: {tip}")
        else:
            text_lines.append("")
            text_lines.append("✅ No errors detected!")
        
        if warnings:
            text_lines.append("")
            text_lines.append("🟠 Warnings:")
            text_lines.append("-" * 30)
            for warn in warnings:
                angle_name = warn.get('angle', '').replace('_', ' ').title()
                deviation = abs(warn.get('deviation', 0.0) or 0.0)
                current = warn.get('current')
                target = warn.get('target')
                expected_min = warn.get('expected_min')
                expected_max = warn.get('expected_max')
                message = warn.get('message', '')
                
                line = f"• {angle_name}"
                if deviation:
                    line += f": {deviation:.1f}° off"
                if current is not None:
                    line += f" (current {current:.1f}°"
                    if target is not None:
                        line += f", ideal {target:.1f}°"
                    elif expected_min is not None and expected_max is not None:
                        line += f", target {expected_min:.1f}-{expected_max:.1f}°"
                    line += ")"
                text_lines.append(line)
                if message:
                    text_lines.append(f"    {message}")
                tip = warn.get('feedback')
                if tip:
                    text_lines.append(f"    Tip: {tip}")
        
        accuracy = analysis_info.get('accuracy')
        if analysis_info.get('has_reference') and accuracy:
            text_lines.append("")
            text_lines.append(f"Reference match accuracy: {accuracy:.0f}%")
        
        self.error_list.setText("\n".join(text_lines))
    
    def navigate_frames(self, frame_offset: int):
        """Navigate forward or backward by a specified number of frames."""
        if self.cap is None:
            return
        
        # Stop playback if playing
        if self.is_playing:
            self.toggle_playback()
        
        # Calculate new frame number
        new_frame = self.current_frame + frame_offset
        
        # Clamp to valid range
        new_frame = max(0, min(new_frame, self.total_frames - 1))
        
        # Load the frame
        self.load_frame(new_frame)
    
    def toggle_playback(self):
        """Toggle video playback."""
        if self.cap is None:
            return
        
        if self.is_playing:
            self.timer.stop()
            self.play_button.setText("▶️ Play")
            self.is_playing = False
        else:
            # Use video's actual FPS for smooth playback
            timer_interval = int(1000 / self.fps) if self.fps > 0 else 33  # Default to ~30 FPS
            self.timer.start(timer_interval)
            self.play_button.setText("⏸️ Pause")
            self.is_playing = True
    
    def stop_playback(self):
        """Stop video playback."""
        self.timer.stop()
        self.is_playing = False
        self.play_button.setText("▶️ Play")
        self.load_frame(0)
    
    def next_frame(self):
        """Move to next frame."""
        if self.current_frame < self.total_frames - 1:
            self.load_frame(self.current_frame + 1)
            
            # Real-time analysis during playback
            if self.is_playing and self.realtime_checkbox.isChecked():
                self.perform_realtime_analysis()
        else:
            self.toggle_playback()  # Stop at end
    
    def perform_realtime_analysis(self):
        """Perform real-time pose analysis during playback."""
        if self.cap is None:
            return
        
        # Get current frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()
        
        if ret:
            # Process frame for pose analysis
            processed_frame, angles, analysis_info = self.pose_analyzer.process_frame(frame)
            
            # Display frame with skeleton
            self.video_display.display_frame(processed_frame)
            
            # Update error list
            self.update_error_list(analysis_info)
    
    def analyze_current_frame(self):
        """Analyze the current frame."""
        if self.cap is None:
            return
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()
        
        if ret:
            processed_frame, angles, analysis_info = self.pose_analyzer.process_frame(frame)
            self.video_display.display_frame(processed_frame)
            # Angle display removed - shown on video only
            pass
            
            # Update analysis text
            self.update_analysis_text(angles, analysis_info)
            self.update_error_list(analysis_info)
    
    def analyze_full_video(self):
        """Analyze the full video."""
        if self.video_path is None:
            QMessageBox.warning(self, "Warning", "Please load a video first")
            return
        
        self.analyze_all_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Start analysis worker
        self.analysis_worker = PoseAnalysisWorker(self.video_path, self.pose_analyzer)
        self.analysis_worker.frame_processed.connect(self.on_frame_processed)
        self.analysis_worker.analysis_complete.connect(self.on_analysis_complete)
        self.analysis_worker.start()
    
    def on_frame_processed(self, frame: np.ndarray, angles: dict, analysis_info: dict):
        """Handle processed frame from worker."""
        self.video_display.display_frame(frame)
        self.angle_display.update_angles(angles)
        self.update_error_list(analysis_info)
    
    def on_analysis_complete(self, results: dict):
        """Handle analysis completion."""
        self.analysis_data = results['data']
        self.analyze_all_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        # Update analysis text
        self.update_analysis_text_from_data()
        
        QMessageBox.information(self, "Analysis Complete", 
                               f"Analyzed {results['analyzed_frames']} frames")
    
    def update_pose_analyzer(self):
        """Update pose analyzer settings."""
        model_complexity = self.model_complexity.currentIndex()
        detection_conf = self.detection_confidence.value()
        tracking_conf = self.tracking_confidence.value()
        
        handedness = 'left' if self.left_handed_checkbox.isChecked() else 'right'
        
        self.pose_analyzer = PoseAnalyzer(
            model_complexity=model_complexity,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
            reference_analyzer=self.reference_analyzer
        )
        self.pose_analyzer.set_handedness(handedness)

    def update_analysis_text(self, angles: dict, analysis_info: Optional[Dict[str, Any]] = None):
        """Update analysis text with current angles."""
        text = "Current Frame Analysis:\n\n"
        
        angle_ranges = analysis_info.get('angle_ranges', {}) if analysis_info else {}

        if angles:
            for angle_name, value in angles.items():
                if value is not None:
                    text += f"{angle_name.replace('_', ' ').title()}: {value:.1f}°"
                    range_info = angle_ranges.get(angle_name)
                    if range_info:
                        text += f" (acceptable: {range_info['min']:.1f}° - {range_info['max']:.1f}°)"
                    text += "\n"
        else:
            text += "No pose detected in current frame"
            return  # nothing to append below
        
        if analysis_info:
            similarity = analysis_info.get('lunge_similarity_percent')
            if similarity is not None:
                text += f"\nLunge similarity: {similarity:.1f}%\n"
                if analysis_info.get('is_correct_lunge'):
                    text += "✅ Matches learned lunge window\n"
                else:
                    text += "⚠️ Slight deviation from learned lunge\n"

            action_ok = analysis_info.get('lunge_action_ok')
            if action_ok is not None:
                text += "\nLunge action result: "
                text += "✅ OK" if action_ok else "⚠️ Needs adjustment"
                action_similarity = analysis_info.get('lunge_action_similarity_percent')
                if action_similarity is not None:
                    text += f" ({action_similarity:.1f}% similarity)\n"
                else:
                    text += "\n"

            coaching_entries = analysis_info.get('coaching', [])
            if coaching_entries:
                text += "\nCoaching Tips:\n"
                for entry in coaching_entries:
                    tip = entry.get('feedback')
                    angle_name = entry.get('angle')
                    if tip and angle_name:
                        text += f"- {angle_name.replace('_', ' ').title()}: {tip}\n"

            joint_points = analysis_info.get('joint_points', {})
            if joint_points:
                text += "\nJoint Points (x, y, z normalized):\n"
                for angle_name, coords in joint_points.items():
                    if coords:
                        x, y, z = coords
                        text += f"- {angle_name.replace('_', ' ').title()}: ({x:.2f}, {y:.2f}, {z:.2f})\n"
        
        self.analysis_text.setText(text)
    
    def update_analysis_text_from_data(self):
        """Update analysis text with full video data."""
        if not self.analysis_data:
            return
        
        text = "Full Video Analysis:\n\n"
        text += f"Total frames analyzed: {len(self.analysis_data)}\n\n"
        
        # Calculate statistics
        angle_stats = {}
        numeric_types = (int, float, np.floating)
        for frame_data in self.analysis_data:
            for angle_name, value in frame_data.items():
                if angle_name in ['frame', 'timestamp', 'analysis'] or value is None:
                    continue
                if isinstance(value, numeric_types):
                    if angle_name not in angle_stats:
                        angle_stats[angle_name] = []
                    angle_stats[angle_name].append(value)
        
        for angle_name, values in angle_stats.items():
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                min_val = np.min(values)
                max_val = np.max(values)
                
                text += f"{angle_name.replace('_', ' ').title()}:\n"
                text += f"  Mean: {mean_val:.1f}°\n"
                text += f"  Std: {std_val:.1f}°\n"
                text += f"  Range: {min_val:.1f}° - {max_val:.1f}°\n\n"
        
        self.analysis_text.setText(text)
    
    def export_csv(self):
        """Export analysis data to CSV."""
        if not self.analysis_data:
            QMessageBox.warning(self, "Warning", "No analysis data to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "pose_analysis.csv", "CSV Files (*.csv)"
        )
        
        if file_path:
            import pandas as pd
            df = pd.DataFrame(self.analysis_data)
            df.to_csv(file_path, index=False)
            QMessageBox.information(self, "Success", f"Data exported to {file_path}")
    
    def export_json(self):
        """Export analysis data to JSON."""
        if not self.analysis_data:
            QMessageBox.warning(self, "Warning", "No analysis data to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export JSON", "pose_analysis.json", "JSON Files (*.json)"
        )
        
        if file_path:
            import json
            with open(file_path, 'w') as f:
                json.dump(self.analysis_data, f, indent=2)
            QMessageBox.information(self, "Success", f"Data exported to {file_path}")
    
    def show_about(self):
        """Show about dialog."""
        QMessageBox.about(self, "About", 
                         "Pose Analysis Studio\n\n"
                         "A Qt5-based application for video pose analysis\n"
                         "with comprehensive angle measurements.\n\n"
                         "Built with MediaPipe and OpenCV")
    
    def closeEvent(self, event):
        """Handle application close."""
        if self.analysis_worker and self.analysis_worker.isRunning():
            self.analysis_worker.stop()
            self.analysis_worker.wait()
        
        if self.cap:
            self.cap.release()
        
        event.accept()

def main():
    """Main application entry point."""
    app = QApplication(sys.argv)
    app.setApplicationName("Pose Analysis Studio")
    app.setApplicationVersion("1.0")
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show main window
    window = PoseAnalysisMainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
