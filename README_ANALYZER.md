# Fencing Bout Analyzer - Quick Start Guide

## 🎯 How to Analyze Videos

### Step 1: Upload Reference Videos (One-time setup)

First, you need to upload reference videos to establish ideal angles:

```bash
python3 qt5_pose_analyzer.py
```

Then in the GUI:
1. Click **🔵 "Upload En Garde Video"** - Select a video showing perfect en garde stance
2. Click **🟠 "Upload Lunge Video"** - Select a video showing perfect lunge
3. Close the GUI

This saves reference angles to `reference_angles.json`

### Step 2: Analyze Your Bout Videos

Now analyze any video automatically:

```bash
python3 analyze_bout.py <path_to_video>
```

**Examples:**

```bash
# Analyze a video in the data folder
python3 analyze_bout.py data/Fencing1.mp4

# Analyze any video file
python3 analyze_bout.py /path/to/your/bout.mp4

# Analyze multiple videos
python3 analyze_bout.py data/bout1.mp4
python3 analyze_bout.py data/bout2.mp4
python3 analyze_bout.py data/bout3.mp4
```

### Step 3: View Results

Results are saved in the `results/` folder:
- **Detailed JSON** with frame-by-frame analysis
- **Report TXT** with summary statistics

## 📊 What Gets Analyzed

- **Stance Detection**: Automatically detects en garde, lunge, or standing
- **Angle Measurements**: All joint angles calculated
- **Accuracy Scoring**: Compares against reference videos
- **Frame-by-Frame Data**: Complete analysis of every frame
- **Summary Statistics**: Overall performance metrics

## 🔍 Features

✅ Tracks LEFT side person only  
✅ Reference-based ideal angle comparison  
✅ Automatic stance detection  
✅ Detailed JSON output  
✅ Summary report generation  
✅ Batch processing support  

## 📁 Output Files

Each analysis creates:
- `results/bout_analysis_[filename].json` - Detailed frame data
- `results/report_[filename].txt` - Summary statistics

## 🎬 Quick Example

```bash
# 1. Set up references (one time)
python3 qt5_pose_analyzer.py
# Then upload en garde and lunge videos in the GUI

# 2. Analyze your bout
python3 analyze_bout.py data/my_bout.mp4

# 3. Check results
cat results/report_my_bout.mp4.txt
```

## 🚀 Batch Analysis

To analyze multiple videos at once, create a script:

```bash
#!/bin/bash
for video in data/*.mp4; do
    echo "Analyzing $video"
    python3 analyze_bout.py "$video"
done
```

Save as `analyze_all.sh` and run: `bash analyze_all.sh`

