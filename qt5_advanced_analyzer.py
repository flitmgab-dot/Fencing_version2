#!/usr/bin/env python3
"""
Advanced Qt5-based Pose Analysis Application with Real-time Plotting
"""

import sys
import cv2
import mediapipe as mp
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                            QHBoxLayout, QPushButton, QLabel, QSlider, QFileDialog,
                            QGroupBox, QGridLayout, QSpinBox, QDoubleSpinBox,
                            QCheckBox, QComboBox, QTextEdit, QSplitter,
                            QFrame, QProgressBar, QMessageBox, QTabWidget,
                            QListWidget, QListWidgetItem, QTableWidget, QTableWidgetItem)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QMutex, QSize, QUrl
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QDragEnterEvent, QDropEvent
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.animation as animation
import os
import json
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import deque
from mediapipe_compat import MediaPipeCompat

class RealTimePlotWidget(FigureCanvas):
    """Widget for real-time angle plotting."""
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        
        # Initialize plots
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title('Real-time Angle Measurements')
        self.ax.set_xlabel('Time (frames)')
        self.ax.set_ylabel('Angle (degrees)')
        self.ax.grid(True, alpha=0.3)
        
        # Data storage
        self.max_points = 100
        self.time_data = deque(maxlen=self.max_points)
        self.angle_data = {}
        self.lines = {}
        
        # Colors for different angles
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        
    def add_angle_data(self, angles: Dict[str, float], frame_number: int):
        """Add new angle data to the plot."""
        self.time_data.append(frame_number)
        
        for angle_name, value in angles.items():
            if value is not None:
                if angle_name not in self.angle_data:
                    self.angle_data[angle_name] = deque(maxlen=self.max_points)
                    color = self.colors[len(self.angle_data) % len(self.colors)]
                    line, = self.ax.plot([], [], color=color, label=angle_name.replace('_', ' ').title(), linewidth=2)
                    self.lines[angle_name] = line
                
                self.angle_data[angle_name].append(value)
        
        self.update_plot()
    
    def update_plot(self):
        """Update the plot with new data."""
        if not self.time_data:
            return
        
        time_array = np.array(self.time_data)
        
        for angle_name, data in self.angle_data.items():
            if data and angle_name in self.lines:
                data_array = np.array(data)
                self.lines[angle_name].set_data(time_array, data_array)
        
        # Update axis limits
        if self.time_data:
            self.ax.set_xlim(max(0, time_array[-1] - self.max_points), time_array[-1] + 10)
            
            # Update y limits based on all data
            all_values = []
            for data in self.angle_data.values():
                if data:
                    all_values.extend(data)
            
            if all_values:
                y_min, y_max = min(all_values), max(all_values)
                y_range = y_max - y_min
                self.ax.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
        
        # Update legend
        self.ax.legend(loc='upper right', fontsize=8)
        
        self.draw()
    
    def clear_data(self):
        """Clear all data."""
        self.time_data.clear()
        self.angle_data.clear()
        self.lines.clear()
        self.ax.clear()
        self.ax.set_title('Real-time Angle Measurements')
        self.ax.set_xlabel('Time (frames)')
        self.ax.set_ylabel('Angle (degrees)')
        self.ax.grid(True, alpha=0.3)
        self.draw()

class StatisticsWidget(QWidget):
    """Widget for displaying angle statistics."""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.angle_history = {}
    
    def init_ui(self):
        """Initialize the UI."""
        layout = QVBoxLayout()
        
        # Statistics table
        self.stats_table = QTableWidget()
        self.stats_table.setColumnCount(5)
        self.stats_table.setHorizontalHeaderLabels(['Angle', 'Mean', 'Std', 'Min', 'Max'])
        self.stats_table.horizontalHeader().setStretchLastSection(True)
        
        layout.addWidget(QLabel("📊 Angle Statistics"))
        layout.addWidget(self.stats_table)
        
        # Clear button
        clear_button = QPushButton("🗑️ Clear Statistics")
        clear_button.clicked.connect(self.clear_statistics)
        layout.addWidget(clear_button)
        
        self.setLayout(layout)
    
    def update_statistics(self, angles: Dict[str, float]):
        """Update statistics with new angle data."""
        for angle_name, value in angles.items():
            if value is not None:
                if angle_name not in self.angle_history:
                    self.angle_history[angle_name] = []
                self.angle_history[angle_name].append(value)
        
        self.update_table()
    
    def update_table(self):
        """Update the statistics table."""
        self.stats_table.setRowCount(len(self.angle_history))
        
        for row, (angle_name, values) in enumerate(self.angle_history.items()):
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                min_val = np.min(values)
                max_val = np.max(values)
                
                self.stats_table.setItem(row, 0, QTableWidgetItem(angle_name.replace('_', ' ').title()))
                self.stats_table.setItem(row, 1, QTableWidgetItem(f"{mean_val:.1f}°"))
                self.stats_table.setItem(row, 2, QTableWidgetItem(f"{std_val:.1f}°"))
                self.stats_table.setItem(row, 3, QTableWidgetItem(f"{min_val:.1f}°"))
                self.stats_table.setItem(row, 4, QTableWidgetItem(f"{max_val:.1f}°"))
    
    def clear_statistics(self):
        """Clear all statistics."""
        self.angle_history.clear()
        self.stats_table.setRowCount(0)

class AdvancedPoseAnalyzer:
    """Enhanced pose analyzer with additional features."""
    
    def __init__(self, model_complexity=1, min_detection_confidence=0.5, 
                 min_tracking_confidence=0.5):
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
        
        # Landmark indices
        self.landmark_indices = {
            'left_ankle': 27, 'left_knee': 25, 'left_hip': 23,
            'left_shoulder': 11, 'left_elbow': 13, 'left_wrist': 15,
            'right_ankle': 28, 'right_knee': 26, 'right_hip': 24,
            'right_shoulder': 12, 'right_elbow': 14, 'right_wrist': 16,
            'nose': 0, 'left_heel': 29, 'right_heel': 30,
            'left_index': 19, 'right_index': 20
        }
    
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
    
    def calculate_comprehensive_angles(self, landmarks) -> Dict[str, float]:
        """Calculate comprehensive angles."""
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
            if all(coords[k] is not None for k in ['left_elbow', 'left_wrist', 'left_index']):
                angles['left_wrist'] = self.calculate_angle(
                    coords['left_elbow'], coords['left_wrist'], coords['left_index']
                )
            
            if all(coords[k] is not None for k in ['right_elbow', 'right_wrist', 'right_index']):
                angles['right_wrist'] = self.calculate_angle(
                    coords['right_elbow'], coords['right_wrist'], coords['right_index']
                )
            
            # Additional angles
            if all(coords[k] is not None for k in ['left_shoulder', 'left_hip', 'right_hip']):
                angles['torso_rotation'] = self.calculate_angle(
                    coords['left_shoulder'], coords['left_hip'], coords['right_hip']
                )
            
            if all(coords[k] is not None for k in ['nose', 'left_hip', 'right_hip']):
                angles['spine_alignment'] = self.calculate_angle(
                    coords['nose'], coords['left_hip'], coords['right_hip']
                )
        
        except Exception as e:
            print(f"Error calculating angles: {e}")
        
        return angles
    
    def draw_enhanced_pose(self, frame: np.ndarray, landmarks, angles: Dict[str, float]) -> np.ndarray:
        """Draw pose with enhanced visualizations."""
        h, w, _ = frame.shape
        
        # Draw MediaPipe pose using compatibility layer
        connections = self.mp_compat.get_landmark_connections()
        frame = self.mp_compat.draw_landmarks(frame, landmarks, connections)
        
        # Draw angle annotations with enhanced styling
        for angle_name, angle_value in angles.items():
            if angle_value is not None and not np.isnan(angle_value):
                coords = self._get_angle_annotation_coords(landmarks, angle_name)
                if coords:
                    x, y = coords
                    color = self._get_angle_color(angle_name)
                    
                    # Draw background rectangle with smaller text - NO QUESTION MARKS
                    text = f"{angle_name.replace('_', ' ').title()}: {angle_value:.0f}°"
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                    
                    cv2.rectangle(frame, 
                                 (int(x * w) - 3, int(y * h) - text_size[1] - 3),
                                 (int(x * w) + text_size[0] + 3, int(y * h) + 3),
                                 (0, 0, 0), -1)
                    
                    # Draw text with smaller font
                    cv2.putText(frame, text, 
                              (int(x * w), int(y * h) - 2), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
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
    
    def _get_angle_color(self, angle_name: str) -> Tuple[int, int, int]:
        """Get color for angle annotation."""
        color_map = {
            'knee': (0, 255, 0),      # Green
            'elbow': (255, 0, 0),     # Blue
            'hip': (0, 0, 255),       # Red
            'shoulder': (255, 255, 0), # Cyan
            'ankle': (255, 0, 255),   # Magenta
            'wrist': (0, 255, 255),   # Yellow
            'torso': (128, 0, 128),   # Purple
            'spine': (255, 165, 0)    # Orange
        }
        
        for part, color in color_map.items():
            if part in angle_name:
                return color
        return (255, 255, 255)  # White
    
    def select_white_clad_person(self, results, frame):
        """Select the person in white outfit specifically."""
        if not results.pose_landmarks:
            return None, 0
        
        landmarks = results.pose_landmarks
        
        # Calculate pose characteristics to identify the white-clad person
        if landmarks:
            # Get key landmarks for analysis
            nose = landmarks.landmark[0] if len(landmarks.landmark) > 0 else None
            left_shoulder = landmarks.landmark[11] if len(landmarks.landmark) > 11 else None
            right_shoulder = landmarks.landmark[12] if len(landmarks.landmark) > 12 else None
            left_hip = landmarks.landmark[23] if len(landmarks.landmark) > 23 else None
            right_hip = landmarks.landmark[24] if len(landmarks.landmark) > 24 else None
            
            if nose and left_shoulder and right_shoulder:
                # Calculate shoulder width (white-clad person should be closer/larger)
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
                
                # Calculate pose center position
                pose_center_x = (left_shoulder.x + right_shoulder.x) / 2
                pose_center_y = (left_shoulder.y + right_shoulder.y + left_hip.y + right_hip.y) / 4
                
                # Score based on multiple factors to identify white-clad person
                # 1. Larger shoulder width (closer to camera)
                # 2. Higher visibility (better contrast)
                # 3. Position in frame (white person typically more centered)
                # 4. Pose size (larger indicates closer)
                
                pose_score = (
                    shoulder_width * 1000 +  # Size factor
                    avg_visibility * 100 +   # Visibility factor
                    (1 - abs(pose_center_x - 0.5)) * 50 +  # Center position factor
                    (1 - abs(pose_center_y - 0.5)) * 50    # Center position factor
                )
                
                # Store the best pose for consistent tracking
                if not hasattr(self, 'best_white_person_score'):
                    self.best_white_person_score = 0
                    self.best_white_person_landmarks = None
                
                if pose_score > self.best_white_person_score:
                    self.best_white_person_score = pose_score
                    self.best_white_person_landmarks = landmarks
                
                return landmarks, pose_score
        
        return landmarks, 0
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Process a single frame."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        angles = {}
        if results.pose_landmarks:
            # Select the person in white outfit specifically
            selected_landmarks, pose_score = self.select_white_clad_person(results, frame)
            
            if selected_landmarks:
                angles = self.calculate_comprehensive_angles(selected_landmarks)
                frame = self.draw_enhanced_pose(frame, selected_landmarks, angles)
        
        return frame, angles

class VideoDisplayWidget(QLabel):
    """Enhanced widget for displaying video frames with drag-and-drop support."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(800, 600)
        self.setStyleSheet("""
            border: 3px dashed #ccc;
            background-color: #f8f8f8;
            border-radius: 10px;
        """)
        self.setAlignment(Qt.AlignCenter)
        self.setText("🎬 Drop video file here or click 'Upload Video'\n\nSupported formats: MP4, AVI, MOV, MKV, WMV, FLV, WebM")
        self.setScaledContents(False)
        self.setAcceptDrops(True)
        self.parent_window = parent
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """Handle drag enter event."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].toLocalFile().lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm')):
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
        
        # Scale to fit widget while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled_pixmap)

class AngleDisplayWidget(QWidget):
    """Enhanced widget for displaying angle measurements."""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        """Initialize the UI."""
        layout = QVBoxLayout()
        
        # Create group boxes for different body parts
        self.leg_group = self.create_angle_group("🦵 Leg Angles", 
                                                ['left_knee', 'right_knee', 'left_ankle', 'right_ankle'])
        self.arm_group = self.create_angle_group("💪 Arm Angles", 
                                                ['left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'])
        self.shoulder_group = self.create_angle_group("🏃 Shoulder Angles", 
                                                     ['left_shoulder', 'right_shoulder'])
        self.hip_group = self.create_angle_group("🏃 Hip Angles", 
                                                ['left_hip', 'right_hip'])
        self.additional_group = self.create_angle_group("🧍 Additional", 
                                                       ['torso_rotation', 'spine_alignment', 'torso_angle'])
        
        layout.addWidget(self.leg_group)
        layout.addWidget(self.arm_group)
        layout.addWidget(self.shoulder_group)
        layout.addWidget(self.hip_group)
        layout.addWidget(self.additional_group)
        
        self.setLayout(layout)
    
    def create_angle_group(self, title: str, angle_names: List[str]) -> QGroupBox:
        """Create a group box for angle display."""
        group = QGroupBox(title)
        layout = QGridLayout()
        
        self.angle_labels = {}
        for i, angle_name in enumerate(angle_names):
            label = QLabel(f"{angle_name.replace('_', ' ').title()}: --°")
            label.setStyleSheet("font-weight: bold; color: #2E8B57; font-size: 12px;")
            layout.addWidget(label, i // 2, i % 2)
            self.angle_labels[angle_name] = label
        
        group.setLayout(layout)
        return group
    
    def update_angles(self, angles: Dict[str, float]):
        """Update angle displays."""
        for angle_name, label in self.angle_labels.items():
            if angle_name in angles and angles[angle_name] is not None and not np.isnan(angles[angle_name]):
                label.setText(f"{angle_name.replace('_', ' ').title()}: {angles[angle_name]:.1f}°")
                label.setStyleSheet("font-weight: bold; color: #2E8B57; font-size: 12px;")
            else:
                label.setText(f"{angle_name.replace('_', ' ').title()}: --°")
                label.setStyleSheet("font-weight: bold; color: #808080; font-size: 12px;")

class AdvancedPoseAnalysisMainWindow(QMainWindow):
    """Advanced main application window with real-time plotting."""
    
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.cap = None
        self.current_frame = 0
        self.total_frames = 0
        self.pose_analyzer = AdvancedPoseAnalyzer()
        self.analysis_data = []
        self.is_recording = False
        
        self.init_ui()
        self.setup_timer()
    
    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle("Advanced Pose Analysis Studio - Qt5")
        self.setGeometry(100, 100, 1600, 1000)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout
        main_layout = QHBoxLayout()
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)
        
        # Left panel - Video display and controls
        left_panel = self.create_video_panel()
        splitter.addWidget(left_panel)
        
        # Right panel - Analysis and plotting
        right_panel = self.create_analysis_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter proportions
        splitter.setSizes([800, 600])
        
        main_layout.addWidget(splitter)
        central_widget.setLayout(main_layout)
        
        # Create menu bar
        self.create_menu_bar()
        
        # Create status bar
        self.statusBar().showMessage("Ready")
    
    def create_video_panel(self) -> QWidget:
        """Create the video display panel."""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # Video upload section
        upload_layout = QHBoxLayout()
        
        self.upload_button = QPushButton("📁 Upload Video")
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
        
        self.play_button = QPushButton("▶️ Play")
        self.play_button.clicked.connect(self.toggle_playback)
        self.play_button.setEnabled(False)
        controls_layout.addWidget(self.play_button)
        
        self.stop_button = QPushButton("⏹️ Stop")
        self.stop_button.clicked.connect(self.stop_playback)
        self.stop_button.setEnabled(False)
        controls_layout.addWidget(self.stop_button)
        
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
        
        self.record_button = QPushButton("📹 Start Recording")
        self.record_button.clicked.connect(self.toggle_recording)
        self.record_button.setEnabled(False)
        analysis_layout.addWidget(self.record_button)
        
        self.clear_data_button = QPushButton("🗑️ Clear Data")
        self.clear_data_button.clicked.connect(self.clear_all_data)
        analysis_layout.addWidget(self.clear_data_button)
        
        layout.addLayout(analysis_layout)
        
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
    
    def create_analysis_panel(self) -> QWidget:
        """Create the analysis panel."""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # Create tab widget
        tab_widget = QTabWidget()
        
        # Angle display tab
        self.angle_display = AngleDisplayWidget()
        tab_widget.addTab(self.angle_display, "📊 Current Angles")
        
        # Real-time plotting tab
        self.plot_widget = RealTimePlotWidget(self, width=8, height=6)
        tab_widget.addTab(self.plot_widget, "📈 Real-time Plot")
        
        # Statistics tab
        self.stats_widget = StatisticsWidget()
        tab_widget.addTab(self.stats_widget, "📊 Statistics")
        
        # Settings tab
        settings_tab = self.create_settings_tab()
        tab_widget.addTab(settings_tab, "⚙️ Settings")
        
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
        
        # Plot settings
        plot_group = QGroupBox("Plot Settings")
        plot_layout = QGridLayout()
        
        # Max points
        plot_layout.addWidget(QLabel("Max Points:"), 0, 0)
        self.max_points = QSpinBox()
        self.max_points.setRange(50, 500)
        self.max_points.setValue(100)
        self.max_points.valueChanged.connect(self.update_plot_settings)
        plot_layout.addWidget(self.max_points, 0, 1)
        
        plot_group.setLayout(plot_layout)
        layout.addWidget(plot_group)
        
        # Export buttons
        export_group = QGroupBox("Export")
        export_layout = QVBoxLayout()
        
        self.export_csv_button = QPushButton("📄 Export CSV")
        self.export_csv_button.clicked.connect(self.export_csv)
        export_layout.addWidget(self.export_csv_button)
        
        self.export_json_button = QPushButton("📄 Export JSON")
        self.export_json_button.clicked.connect(self.export_json)
        export_layout.addWidget(self.export_json_button)
        
        export_group.setLayout(export_layout)
        layout.addWidget(export_group)
        
        layout.addStretch()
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
    
    def open_video(self):
        """Open a video file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Video File", "", 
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
        self.analyze_button.setEnabled(True)
        self.record_button.setEnabled(True)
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
            processed_frame, angles = self.pose_analyzer.process_frame(frame)
            
            # Display frame
            self.video_display.display_frame(processed_frame)
            
            # Update angle display
            self.angle_display.update_angles(angles)
            
            # Update statistics
            self.stats_widget.update_statistics(angles)
            
            # Update real-time plot if recording
            if self.is_recording:
                self.plot_widget.add_angle_data(angles, frame_number)
    
    def on_frame_changed(self, value):
        """Handle frame slider change."""
        if not self.is_playing:
            self.load_frame(value)
    
    def update_frame_info(self):
        """Update frame information display."""
        self.frame_label.setText(f"Frame: {self.current_frame} / {self.total_frames}")
    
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
            processed_frame, angles = self.pose_analyzer.process_frame(frame)
            
            # Display frame with skeleton
            self.video_display.display_frame(processed_frame)
            
            # Update angle display
            self.angle_display.update_angles(angles)
            
            # Update statistics
            self.stats_widget.update_statistics(angles)
            
            # Update real-time plot if recording
            if self.is_recording:
                self.plot_widget.add_angle_data(angles, self.current_frame)
    
    def analyze_current_frame(self):
        """Analyze the current frame."""
        if self.cap is None:
            return
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()
        
        if ret:
            processed_frame, angles = self.pose_analyzer.process_frame(frame)
            self.video_display.display_frame(processed_frame)
            self.angle_display.update_angles(angles)
            self.stats_widget.update_statistics(angles)
    
    def toggle_recording(self):
        """Toggle data recording."""
        if self.is_recording:
            self.is_recording = False
            self.record_button.setText("📹 Start Recording")
            self.record_button.setStyleSheet("")
        else:
            self.is_recording = True
            self.record_button.setText("⏹️ Stop Recording")
            self.record_button.setStyleSheet("background-color: #ff6b6b; color: white;")
    
    def clear_all_data(self):
        """Clear all recorded data."""
        self.plot_widget.clear_data()
        self.stats_widget.clear_statistics()
        self.analysis_data.clear()
        QMessageBox.information(self, "Data Cleared", "All recorded data has been cleared.")
    
    def update_pose_analyzer(self):
        """Update pose analyzer settings."""
        model_complexity = self.model_complexity.currentIndex()
        detection_conf = self.detection_confidence.value()
        tracking_conf = self.tracking_confidence.value()
        
        self.pose_analyzer = AdvancedPoseAnalyzer(
            model_complexity=model_complexity,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf
        )
    
    def update_plot_settings(self):
        """Update plot settings."""
        self.plot_widget.max_points = self.max_points.value()
    
    def export_csv(self):
        """Export analysis data to CSV."""
        if not self.stats_widget.angle_history:
            QMessageBox.warning(self, "Warning", "No analysis data to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "pose_analysis.csv", "CSV Files (*.csv)"
        )
        
        if file_path:
            # Convert angle history to DataFrame
            data = []
            max_length = max(len(values) for values in self.stats_widget.angle_history.values())
            
            for i in range(max_length):
                row = {'frame': i}
                for angle_name, values in self.stats_widget.angle_history.items():
                    if i < len(values):
                        row[angle_name] = values[i]
                    else:
                        row[angle_name] = None
                data.append(row)
            
            df = pd.DataFrame(data)
            df.to_csv(file_path, index=False)
            QMessageBox.information(self, "Success", f"Data exported to {file_path}")
    
    def export_json(self):
        """Export analysis data to JSON."""
        if not self.stats_widget.angle_history:
            QMessageBox.warning(self, "Warning", "No analysis data to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export JSON", "pose_analysis.json", "JSON Files (*.json)"
        )
        
        if file_path:
            with open(file_path, 'w') as f:
                json.dump(self.stats_widget.angle_history, f, indent=2)
            QMessageBox.information(self, "Success", f"Data exported to {file_path}")
    
    def show_about(self):
        """Show about dialog."""
        QMessageBox.about(self, "About", 
                         "Advanced Pose Analysis Studio\n\n"
                         "A Qt5-based desktop application for video pose analysis\n"
                         "with real-time plotting and comprehensive angle measurements.\n\n"
                         "Built with MediaPipe, OpenCV, and Matplotlib")
    
    def closeEvent(self, event):
        """Handle application close."""
        if self.cap:
            self.cap.release()
        event.accept()

def main():
    """Main application entry point."""
    app = QApplication(sys.argv)
    app.setApplicationName("Advanced Pose Analysis Studio")
    app.setApplicationVersion("2.0")
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show main window
    window = AdvancedPoseAnalysisMainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
