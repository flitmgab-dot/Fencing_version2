# 🖥️ Qt5 Pose Analysis Studio - Desktop Guide

## Quick Start

```bash
python run_qt5_app.py
```

Choose from:
1. **Basic Qt5 App** - Simple desktop interface
2. **Advanced Qt5 App** - Desktop with real-time plotting
3. **Both Qt5 apps** - Run simultaneously
4. **Web apps** - Browser-based interfaces
5. **All applications** - Complete suite

## 🎬 Basic Qt5 Application

### Features
- **Native Desktop Interface** - No browser required
- **Video Upload & Playback** - Drag & drop video files
- **Frame Navigation** - Slider and button controls
- **Real-time Pose Detection** - MediaPipe integration
- **Angle Measurements** - Comprehensive joint angles
- **Settings Panel** - Adjustable detection parameters
- **Data Export** - CSV/JSON export capabilities

### Interface Layout
```
┌─────────────────────────────────────────────────────────┐
│ File  Help                                              │
├─────────────────────────────────────────────────────────┤
│ ┌─────────────────┐ ┌─────────────────────────────────┐ │
│ │                 │ │ 📊 Current Angles               │ │
│ │   Video Display │ │ ┌─────────────────────────────┐ │ │
│ │                 │ │ │ 🦵 Leg Angles               │ │ │
│ │                 │ │ │ Left Knee: 120.5°           │ │ │
│ │                 │ │ │ Right Knee: 118.2°          │ │ │
│ │                 │ │ │ Left Ankle: 95.3°           │ │ │
│ │                 │ │ │ Right Ankle: 97.1°          │ │ │
│ │                 │ │ └─────────────────────────────┘ │ │
│ │                 │ │ ┌─────────────────────────────┐ │ │
│ │                 │ │ │ 💪 Arm Angles              │ │ │
│ │                 │ │ │ Left Elbow: 145.2°        │ │ │
│ │                 │ │ │ Right Elbow: 142.8°        │ │ │
│ │                 │ │ │ Left Wrist: 160.1°         │ │ │
│ │                 │ │ │ Right Wrist: 158.9°        │ │ │
│ │                 │ │ └─────────────────────────────┘ │ │
│ └─────────────────┘ └─────────────────────────────────┘ │
│ ▶️ Play  ⏹️ Stop  [━━━━━━━━━━━━━━━━━━━━] Frame: 45/120 │
│ 🔍 Analyze  📊 Analyze Full Video  ████████████ 100%  │
└─────────────────────────────────────────────────────────┘
```

### Controls
- **Video Controls**: Play, Pause, Stop, Frame slider
- **Analysis**: Current frame analysis, Full video analysis
- **Settings**: Model complexity, confidence thresholds
- **Export**: CSV/JSON data export

## 🏃 Advanced Qt5 Application

### Enhanced Features
- **Real-time Plotting** - Live angle graphs
- **Statistical Analysis** - Mean, std, min, max
- **Data Recording** - Continuous angle tracking
- **Enhanced Visualization** - Color-coded annotations
- **Advanced Settings** - Plot configuration
- **Multi-tab Interface** - Organized workflow

### Interface Layout
```
┌─────────────────────────────────────────────────────────────────────────┐
│ File  Help                                                              │
├─────────────────────────────────────────────────────────────────────────┤
│ ┌─────────────────┐ ┌─────────────────────────────────────────────────┐ │
│ │                 │ │ 📊 Current Angles  📈 Real-time Plot  📊 Stats  │ │
│ │   Video Display │ │ ┌─────────────────────────────────────────────┐ │ │
│ │                 │ │ │ 🦵 Leg Angles               💪 Arm Angles │ │ │
│ │                 │ │ │ Left Knee: 120.5°          Left Elbow: 145°│ │ │
│ │                 │ │ │ Right Knee: 118.2°         Right Elbow: 142°│ │ │
│ │                 │ │ │ Left Ankle: 95.3°         Left Wrist: 160°│ │ │
│ │                 │ │ │ Right Ankle: 97.1°        Right Wrist: 158°│ │ │
│ │                 │ │ └─────────────────────────────────────────────┘ │ │
│ │                 │ │ ┌─────────────────────────────────────────────┐ │ │
│ │                 │ │ │ 📈 Real-time Angle Plot                     │ │ │
│ │                 │ │ │    180° ┌─────────────────────────────────┐ │ │ │
│ │                 │ │ │    160° │     ●                           │ │ │ │
│ │                 │ │ │    140° │   ●   ●                         │ │ │ │
│ │                 │ │ │    120° │ ●       ●                       │ │ │ │
│ │                 │ │ │    100° └─────────────────────────────────┘ │ │ │
│ │                 │ │ │          0    20    40    60    80    100 │ │ │
│ │                 │ │ └─────────────────────────────────────────────┘ │ │
│ └─────────────────┘ └─────────────────────────────────────────────────┘ │
│ ▶️ Play  ⏹️ Stop  [━━━━━━━━━━━━━━━━━━━━] Frame: 45/120  📹 Recording │
│ 🔍 Analyze  📹 Start Recording  🗑️ Clear Data                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Tabs

#### 📊 Current Angles Tab
- Real-time angle measurements
- Organized by body parts
- Color-coded displays
- Live updates

#### 📈 Real-time Plot Tab
- Live angle graphs
- Multiple angle overlays
- Configurable time window
- Interactive zoom/pan

#### 📊 Statistics Tab
- Statistical analysis table
- Mean, std, min, max values
- Data clearing options
- Export capabilities

#### ⚙️ Settings Tab
- Detection parameters
- Plot configuration
- Export options
- Model settings

## 🎯 Angle Measurements

### Comprehensive Joint Analysis

#### 🦵 **Leg Angles**
- **Knee Angles**: Hip → Knee → Ankle
- **Ankle Angles**: Knee → Ankle → Heel

#### 💪 **Arm Angles**
- **Elbow Angles**: Shoulder → Elbow → Wrist
- **Wrist Angles**: Elbow → Wrist → Finger
- **Shoulder Angles**: Nose → Shoulder → Elbow

#### 🏃 **Core Angles**
- **Hip Angles**: Shoulder → Hip → Knee
- **Torso Rotation**: Shoulder → Hip → Hip
- **Spine Alignment**: Nose → Hip → Hip

## 🎛️ Settings & Configuration

### Detection Settings
- **Model Complexity**: 0 (fast) to 2 (accurate)
- **Detection Confidence**: 0.0 to 1.0
- **Tracking Confidence**: 0.0 to 1.0

### Plot Settings (Advanced App)
- **Max Points**: 50-500 data points
- **Update Rate**: Real-time or manual
- **Color Scheme**: Automatic assignment

### Video Settings
- **Playback Speed**: 0.1x to 5.0x
- **Frame Navigation**: Slider or buttons
- **Auto-play**: Continuous or frame-by-frame

## 📊 Data Export

### Export Formats
- **CSV**: Spreadsheet format with all angle data
- **JSON**: Structured data with metadata
- **Statistics**: Summary tables and analysis

### Export Options
- **Current Session**: Export recorded data
- **Full Analysis**: Complete video analysis
- **Custom Range**: Selected frame ranges
- **Filtered Data**: Specific angle types

## 🔧 Usage Workflow

### Basic Analysis
1. **Load Video**: File → Open Video
2. **Navigate**: Use slider or playback controls
3. **Analyze**: Click "Analyze Current Frame"
4. **View Results**: Check angle measurements
5. **Export**: Save data if needed

### Advanced Analysis
1. **Load Video**: File → Open Video
2. **Start Recording**: Click "Start Recording"
3. **Play Video**: Let it run to collect data
4. **View Plots**: Check real-time graphs
5. **Analyze Statistics**: Review statistical data
6. **Export Results**: Save comprehensive data

## 🚀 Performance Tips

### Optimization
- Use Model Complexity 0 for faster processing
- Lower confidence thresholds for better detection
- Reduce plot points for better performance
- Close other applications

### Troubleshooting
- **Poor Detection**: Adjust confidence settings
- **Slow Performance**: Lower model complexity
- **Memory Issues**: Clear data regularly
- **Display Issues**: Check video format support

## 🎨 Visual Features

### Color Coding
- **Green**: Knee angles
- **Blue**: Elbow angles
- **Red**: Hip angles
- **Cyan**: Shoulder angles
- **Magenta**: Ankle angles
- **Yellow**: Wrist angles
- **Purple**: Torso angles
- **Orange**: Spine angles

### Enhanced Visualization
- **Background Rectangles**: Better text readability
- **Real-time Updates**: Live angle display
- **Statistical Overlays**: Mean/std indicators
- **Trend Lines**: Angle progression

## 📱 System Requirements

### Minimum Requirements
- **OS**: Windows 10, macOS 10.14, Ubuntu 18.04
- **Python**: 3.7+
- **RAM**: 4GB
- **Storage**: 2GB free space

### Recommended Requirements
- **OS**: Windows 11, macOS 12+, Ubuntu 20.04+
- **Python**: 3.9+
- **RAM**: 8GB+
- **Storage**: 5GB+ free space
- **GPU**: Dedicated graphics card (optional)

## 🔒 Privacy & Security

- **Local Processing**: All analysis done locally
- **No Network**: No data sent to external servers
- **Temporary Files**: Auto-cleanup on exit
- **Data Control**: Full control over exported data

## 📞 Support & Troubleshooting

### Common Issues
1. **Application won't start**: Check Python/PyQt5 installation
2. **Video won't load**: Verify video format support
3. **Poor detection**: Adjust confidence settings
4. **Slow performance**: Lower model complexity

### Getting Help
1. Check console output for error messages
2. Verify all dependencies are installed
3. Try with different video files
4. Adjust detection settings
5. Check system requirements

---

**Happy Analyzing! 🎬🤸‍♂️**

*Built with PyQt5, MediaPipe, OpenCV, and Matplotlib*
