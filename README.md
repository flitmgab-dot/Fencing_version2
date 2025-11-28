# Fencing Pose Analysis

A comprehensive computer vision application that uses MediaPipe to perform skeletal pose estimation on videos with interactive UI and detailed angle measurements.

## Features

- **Interactive Web UI** with video upload and real-time analysis
- **Real-time pose detection** using MediaPipe's pose estimation model
- **Comprehensive angle measurements** for ankles, knees, shoulders, hips, elbows, and wrists
- **Video processing** with pose overlay visualization
- **Advanced analytics** with charts and statistical analysis
- **Data export** to CSV/JSON format for further analysis
- **Color-coded pose connections** for different body parts
- **Frame-by-frame navigation** and analysis

## Installation & Usage

### Quick Start (Recommended)
```bash
python run_ui.py
```

This will give you options to run:
1. **Basic Pose Analysis** - Simple frame-by-frame analysis
2. **Advanced Pose Analysis** - Full video analytics with charts and statistics
3. **Both applications** - Run simultaneously on different ports

### Manual Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run basic UI
streamlit run pose_analysis_ui.py

# Run advanced UI
streamlit run advanced_pose_ui.py
```

## UI Applications

### 🎬 Basic Pose Analysis UI
- **Video Upload**: Drag and drop any video file
- **Frame Navigation**: Slider to navigate through frames
- **Real-time Analysis**: Live pose detection with angle measurements
- **Angle Display**: Organized by body parts (legs, arms, core, alignment)
- **Settings**: Adjustable detection confidence and model complexity

### 🏃 Advanced Pose Analysis UI
- **Full Video Analytics**: Analyze entire video sequences
- **Interactive Charts**: Plotly charts showing angle trends over time
- **Statistical Analysis**: Mean, std, min, max for all angles
- **Correlation Matrix**: See how different angles relate to each other
- **Data Export**: Download CSV/JSON with all analysis data
- **Multi-tab Interface**: Frame analysis, video analytics, and data export

## Angle Measurements

The system calculates and displays angles for:

### 🦵 **Leg Angles**
- **Knee angles**: Hip-knee-ankle measurements
- **Ankle angles**: Knee-ankle-heel measurements

### 💪 **Arm Angles**  
- **Elbow angles**: Shoulder-elbow-wrist measurements
- **Wrist angles**: Elbow-wrist-finger measurements
- **Shoulder angles**: Nose-shoulder-elbow measurements

### 🏃 **Core Angles**
- **Hip angles**: Shoulder-hip-knee measurements
- **Torso rotation**: Shoulder-hip-hip measurements
- **Spine alignment**: Nose-hip-hip measurements

## Usage

1. **Upload Video**: Use the file uploader to select any video file
2. **Navigate Frames**: Use the slider to move through video frames
3. **View Angles**: See real-time angle measurements in the sidebar
4. **Analyze Full Video**: Click "Analyze Full Video" for comprehensive analytics
5. **Export Data**: Download CSV/JSON files with all measurements

## Key Features

### Pose Detection
- Uses MediaPipe's state-of-the-art pose estimation
- Tracks 33 body landmarks
- Real-time processing with confidence thresholds

### Fencing Analysis
- Calculates arm angles for fencing technique analysis
- Tracks pose changes over time
- Provides statistical analysis of movements

### Visualization
- Color-coded connections for different body parts:
  - **Green**: Torso connections
  - **Blue**: Arm connections  
  - **Red**: Leg connections
  - **Cyan**: Head connections
- Real-time frame information overlay
- Detection rate statistics

## Configuration

You can modify the analysis parameters in `fencing_pose_analysis.py`:

```python
analyzer = FencingPoseAnalyzer(
    model_complexity=1,           # 0, 1, or 2 (higher = more accurate, slower)
    min_detection_confidence=0.5, # Minimum confidence for detection
    min_tracking_confidence=0.5   # Minimum confidence for tracking
)
```

## Requirements

- Python 3.7+
- MediaPipe 0.10.8
- OpenCV 4.8.1.78
- NumPy 1.24.3

## Troubleshooting

### Common Issues

1. **Video not found**: Ensure `data/Fencing1.mp4` exists
2. **Import errors**: Run `pip install -r requirements.txt`
3. **Performance issues**: Lower `model_complexity` to 0
4. **Poor detection**: Adjust confidence thresholds

### Performance Tips

- Use `model_complexity=0` for faster processing
- Lower confidence thresholds for better detection
- Process shorter video segments for testing

## Analysis Results

The application provides:
- Total frames processed
- Number of poses detected
- Detection rate percentage
- Fencing-specific metrics (arm angles)
- Detailed landmark coordinates for each frame

## Future Enhancements

- Fencing technique classification
- Movement pattern analysis
- Performance metrics calculation
- Multi-person detection
- Real-time coaching feedback
