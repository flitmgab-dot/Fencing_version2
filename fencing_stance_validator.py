#!/usr/bin/env python3
"""
Fencing Stance Validator
Validates fencing stances and flags incorrect angles
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


class FencingStanceValidator:
    """Validates fencing stances and provides feedback on incorrect angles."""
    
    def __init__(self):
        """Initialize the stance validator with proper angle ranges."""
        
        # En Garde (Ready Stance) - Right of the line
        self.en_garde_ranges = {
            # Ankles
            'left_ankle': (80, 90, "Front ankle should be 80-90° (slightly dorsiflexed)"),
            'right_ankle': (100, 110, "Back ankle should be 100-110° (plantarflexed, heel slightly lifted)"),
            
            # Knees
            'left_knee': (100, 120, "Front knee should be 100-120° (bent, above ankle)"),
            'right_knee': (120, 140, "Back knee should be 120-140° (bent but less than front)"),
            
            # Hips
            'left_hip': (100, 120, "Front hip should be 100-120° (lowered but upright)"),
            'right_hip': (100, 120, "Back hip should be 100-120° (lowered but upright)"),
            
            # Shoulders
            'left_shoulder': (80, 100, "Weapon arm shoulder should be 80-100° (extended but not locked)"),
            'right_shoulder': (30, 45, "Rear arm shoulder should be 30-45° (abducted)"),
            
            # Elbows
            'left_elbow': (160, 175, "Weapon arm elbow should be 160-175° (slight bend)"),
            'right_elbow': (90, 110, "Rear arm elbow should be 90-110° (bent)"),
            
            # Wrists
            'left_wrist': (10, 20, "Weapon arm wrist should be 10-20° (extended for control)"),
            'right_wrist': (10, 20, "Rear arm wrist should be 10-20° (neutral)"),
            
            # Spine alignment
            'spine_alignment': (10, 15, "Spine should have 10-15° forward lean"),
        }
        
        # Lunge (Attack) Stance
        self.lunge_ranges = {
            # Ankles
            'left_ankle': (75, 85, "Front ankle should be 75-85° (dorsiflexed)"),
            'right_ankle': (130, 150, "Back ankle should be 130-150° (plantarflexed, strong push)"),
            
            # Knees
            'left_knee': (90, 100, "Front knee should be 90-100° (absorbs impact)"),
            'right_knee': (170, 180, "Back knee should be 170-180° (nearly straight, drives power)"),
            
            # Hips
            'left_hip': (90, 110, "Front hip should be 90-110° (flexed)"),
            'right_hip': (150, 170, "Back hip should be 150-170° (extended for split)"),
            
            # Shoulders
            'left_shoulder': (160, 180, "Weapon arm shoulder should be 160-180° (full reach)"),
            'right_shoulder': (60, 90, "Rear arm shoulder should be 60-90° (counterbalance)"),
            
            # Elbows
            'left_elbow': (170, 180, "Weapon arm elbow should be 170-180° (almost straight for max reach)"),
            'right_elbow': (90, 120, "Rear arm elbow should be 90-120° (counterbalance)"),
            
            # Wrists
            'left_wrist': (10, 30, "Weapon arm wrist should be 10-30° (blade control)"),
            'right_wrist': (10, 30, "Rear arm wrist should be 10-30° (neutral)"),
            
            # Spine alignment
            'spine_alignment': (10, 20, "Spine should have 10-20° forward lean"),
        }
        
        # Tolerance for angle detection (degrees)
        self.tolerance = 10  # Allow 10 degrees of deviation
    
    def detect_stance(self, angles: Dict[str, float]) -> str:
        """
        Detect which stance the fencer is in based on current angles.
        Returns: 'en_garde', 'lunge', or 'unknown'
        """
        if not angles:
            return 'unknown'
        
        # Key indicators for lunge vs en garde
        lunge_indicators = 0
        en_garde_indicators = 0
        
        # Check back knee (key differentiator)
        if 'right_knee' in angles and angles['right_knee'] is not None:
            if 170 <= angles['right_knee'] <= 180:
                lunge_indicators += 3  # Strong indicator
            elif 120 <= angles['right_knee'] <= 140:
                en_garde_indicators += 3
        
        # Check weapon arm extension
        if 'left_elbow' in angles and angles['left_elbow'] is not None:
            if 170 <= angles['left_elbow'] <= 180:
                lunge_indicators += 2
            elif 160 <= angles['left_elbow'] <= 175:
                en_garde_indicators += 2
        
        # Check front knee
        if 'left_knee' in angles and angles['left_knee'] is not None:
            if 90 <= angles['left_knee'] <= 100:
                lunge_indicators += 2
            elif 100 <= angles['left_knee'] <= 120:
                en_garde_indicators += 2
        
        # Determine stance
        if lunge_indicators > en_garde_indicators and lunge_indicators >= 3:
            return 'lunge'
        elif en_garde_indicators > lunge_indicators and en_garde_indicators >= 3:
            return 'en_garde'
        else:
            return 'unknown'
    
    def validate_angles(self, angles: Dict[str, float], stance: str = None) -> Dict[str, any]:
        """
        Validate angles against expected ranges.
        Returns a dictionary with validation results.
        """
        if stance is None:
            stance = self.detect_stance(angles)
        
        # Get appropriate ranges based on stance
        if stance == 'lunge':
            ranges = self.lunge_ranges
        elif stance == 'en_garde':
            ranges = self.en_garde_ranges
        else:
            return {
                'stance': 'unknown',
                'valid': True,
                'errors': [],
                'warnings': []
            }
        
        errors = []
        warnings = []
        
        for angle_name, (min_val, max_val, description) in ranges.items():
            if angle_name in angles and angles[angle_name] is not None:
                angle_value = angles[angle_name]
                
                # Check if angle is significantly out of range
                if angle_value < min_val - self.tolerance:
                    errors.append({
                        'joint': angle_name,
                        'current': angle_value,
                        'expected_min': min_val,
                        'expected_max': max_val,
                        'message': f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}° is too low (should be {min_val}-{max_val}°)",
                        'description': description
                    })
                elif angle_value > max_val + self.tolerance:
                    errors.append({
                        'joint': angle_name,
                        'current': angle_value,
                        'expected_min': min_val,
                        'expected_max': max_val,
                        'message': f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}° is too high (should be {min_val}-{max_val}°)",
                        'description': description
                    })
                elif angle_value < min_val or angle_value > max_val:
                    # Within tolerance but still outside ideal range
                    warnings.append({
                        'joint': angle_name,
                        'current': angle_value,
                        'expected_min': min_val,
                        'expected_max': max_val,
                        'message': f"{angle_name.replace('_', ' ').title()}: {angle_value:.1f}° is slightly off (ideal: {min_val}-{max_val}°)",
                        'description': description
                    })
        
        return {
            'stance': stance,
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'total_issues': len(errors) + len(warnings)
        }
    
    def get_angle_status(self, angle_name: str, angle_value: float, stance: str) -> Tuple[str, str]:
        """
        Get the status of a specific angle.
        Returns: (status, color) where status is 'good', 'warning', or 'error'
        """
        if stance == 'lunge':
            ranges = self.lunge_ranges
        elif stance == 'en_garde':
            ranges = self.en_garde_ranges
        else:
            return 'unknown', 'gray'
        
        if angle_name not in ranges:
            return 'unknown', 'gray'
        
        min_val, max_val, _ = ranges[angle_name]
        
        if angle_value < min_val - self.tolerance or angle_value > max_val + self.tolerance:
            return 'error', 'red'
        elif angle_value < min_val or angle_value > max_val:
            return 'warning', 'orange'
        else:
            return 'good', 'green'
    
    def format_validation_message(self, validation_result: Dict) -> str:
        """Format validation results as a readable message."""
        stance = validation_result['stance']
        errors = validation_result['errors']
        warnings = validation_result['warnings']
        
        if stance == 'unknown':
            return "Stance: Unknown - Unable to detect proper fencing stance"
        
        stance_name = "En Garde" if stance == 'en_garde' else "Lunge"
        message = f"Stance: {stance_name}\n\n"
        
        if validation_result['valid'] and len(warnings) == 0:
            message += "✅ All angles are correct! Perfect form!\n"
        else:
            if errors:
                message += "🔴 ERRORS (Significant Issues):\n"
                for error in errors:
                    message += f"  • {error['message']}\n"
                    message += f"    → {error['description']}\n"
                message += "\n"
            
            if warnings:
                message += "⚠️ WARNINGS (Minor Adjustments Needed):\n"
                for warning in warnings:
                    message += f"  • {warning['message']}\n"
                    message += f"    → {warning['description']}\n"
        
        return message

