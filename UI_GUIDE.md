# 🎬 Pose Analysis Studio - UI Guide

## Quick Start

```bash
python run_ui.py
```

Choose from:
1. **Basic UI** (Port 8501) - Simple frame analysis
2. **Advanced UI** (Port 8502) - Full video analytics  
3. **Both** - Run simultaneously

## 🎬 Basic Pose Analysis UI

### Features
- **Video Upload**: Drag & drop any video file
- **Frame Navigation**: Slider to scrub through frames
- **Real-time Angles**: Live angle measurements
- **Settings Panel**: Adjust detection parameters

### How to Use
1. Upload a video file using the sidebar
2. Use the frame slider to navigate
3. View angle measurements in real-time
4. Adjust detection settings as needed

### Angle Measurements
- **🦵 Legs**: Knee and ankle angles
- **💪 Arms**: Elbow, wrist, and shoulder angles  
- **🏃 Core**: Hip and torso angles
- **🧍 Alignment**: Spine and body alignment

## 🏃 Advanced Pose Analysis UI

### Features
- **Full Video Analysis**: Process entire video sequences
- **Interactive Charts**: Plotly visualizations
- **Statistical Analysis**: Comprehensive metrics
- **Data Export**: CSV/JSON downloads
- **Multi-tab Interface**: Organized workflow

### Tabs

#### 🎬 Frame Analysis Tab
- Same as Basic UI but with enhanced visualization
- Color-coded angle annotations
- Enhanced pose drawing

#### 📈 Video Analytics Tab
- **Angle Trends**: Time-series plots of all angles
- **Statistical Summary**: Mean, std, min, max values
- **Correlation Matrix**: How angles relate to each other
- **Interactive Selection**: Choose which angles to analyze

#### 📊 Data Export Tab
- **CSV Download**: Spreadsheet format
- **JSON Download**: Structured data format
- **Data Preview**: First 20 rows
- **Summary Statistics**: Complete statistical overview

## 🎯 Key Angle Measurements

### Leg Analysis
- **Knee Angle**: Hip → Knee → Ankle
- **Ankle Angle**: Knee → Ankle → Heel

### Arm Analysis  
- **Elbow Angle**: Shoulder → Elbow → Wrist
- **Wrist Angle**: Elbow → Wrist → Finger
- **Shoulder Angle**: Nose → Shoulder → Elbow

### Core Analysis
- **Hip Angle**: Shoulder → Hip → Knee
- **Torso Rotation**: Shoulder → Hip → Hip
- **Spine Alignment**: Nose → Hip → Hip

## 🎛️ Settings & Controls

### Detection Settings
- **Model Complexity**: 0 (fast) to 2 (accurate)
- **Detection Confidence**: 0.0 to 1.0
- **Tracking Confidence**: 0.0 to 1.0

### Video Controls
- **Frame Navigation**: Slider or buttons
- **Playback Speed**: Adjustable in advanced UI
- **Sample Rate**: For full video analysis

## 📊 Data Export Options

### CSV Format
- Frame number and timestamp
- All angle measurements
- Statistical summaries
- Easy to import into Excel/Google Sheets

### JSON Format
- Structured data with metadata
- Complete pose landmark data
- Analysis parameters
- Machine-readable format

## 🔧 Troubleshooting

### Common Issues
1. **Video not loading**: Check file format (MP4, AVI, MOV, MKV)
2. **Poor detection**: Lower confidence thresholds
3. **Slow performance**: Reduce model complexity
4. **Missing angles**: Ensure person is fully visible

### Performance Tips
- Use Model Complexity 0 for faster processing
- Lower confidence thresholds for better detection
- Sample every 5-10 frames for full video analysis
- Close other applications for better performance

## 🚀 Advanced Features

### Full Video Analysis
- Processes entire video sequences
- Samples frames at configurable intervals
- Generates comprehensive datasets
- Creates trend visualizations

### Statistical Analysis
- Mean, standard deviation, min, max
- Correlation analysis between angles
- Time-series trend analysis
- Data quality metrics

### Export Capabilities
- Multiple format support
- Batch processing options
- Custom sampling rates
- Metadata preservation

## 📱 Browser Compatibility

- **Chrome**: Recommended
- **Firefox**: Supported
- **Safari**: Supported
- **Edge**: Supported

## 🔒 Privacy & Security

- All processing happens locally
- No data sent to external servers
- Temporary files are cleaned up
- Video files are not stored permanently

## 📞 Support

For issues or questions:
1. Check the console output for error messages
2. Verify all dependencies are installed
3. Try with a different video file
4. Adjust detection settings
5. Check browser compatibility

---

**Happy Analyzing! 🎬🤸‍♂️**
