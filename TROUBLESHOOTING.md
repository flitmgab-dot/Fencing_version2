# 🔧 Troubleshooting Guide

## Common Installation Issues

### 1. Metadata Generation Failed

**Error**: `error: metadata-generation-failed`

**Solutions**:

#### Option A: Use the setup script
```bash
python setup_environment.py
```

#### Option B: Manual installation
```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install packages one by one
pip install numpy
pip install opencv-python
pip install matplotlib
pip install pandas
pip install PyQt5
pip install mediapipe
```

#### Option C: Use conda (recommended for complex environments)
```bash
# Install conda if you don't have it
# Then create a new environment
conda create -n pose_analysis python=3.9
conda activate pose_analysis
conda install numpy opencv matplotlib pandas
pip install PyQt5 mediapipe
```

### 2. PyQt5 Installation Issues

**Error**: `PyQt5 installation failed`

**Solutions**:

#### macOS:
```bash
# Install system dependencies
brew install cmake protobuf

# Install PyQt5
pip install PyQt5
```

#### Ubuntu/Debian:
```bash
# Install system dependencies
sudo apt update
sudo apt install python3-pyqt5 python3-pyqt5-dev

# Install PyQt5
pip install PyQt5
```

#### Windows:
```bash
# Install Visual Studio Build Tools first
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# Then install PyQt5
pip install PyQt5
```

### 3. MediaPipe Installation Issues

**Error**: `MediaPipe installation failed`

**Solutions**:

#### Option A: Install system dependencies
```bash
# macOS
brew install cmake protobuf

# Ubuntu/Debian
sudo apt install cmake protobuf-compiler libprotobuf-dev

# Then install MediaPipe
pip install mediapipe
```

#### Option B: Use pre-compiled wheels
```bash
pip install --only-binary=all mediapipe
```

#### Option C: Install from conda-forge
```bash
conda install -c conda-forge mediapipe
```

### 4. OpenCV Installation Issues

**Error**: `OpenCV installation failed`

**Solutions**:

#### Option A: Install opencv-python-headless
```bash
pip install opencv-python-headless
```

#### Option B: Use conda
```bash
conda install opencv
```

### 5. Matplotlib Backend Issues

**Error**: `Matplotlib backend not found`

**Solutions**:

#### Option A: Install GUI backend
```bash
pip install PyQt5
```

#### Option B: Set backend manually
```python
import matplotlib
matplotlib.use('Qt5Agg')
```

## System-Specific Solutions

### macOS

#### Install Homebrew (if not installed)
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

#### Install system dependencies
```bash
brew install cmake protobuf python@3.9
```

#### Create virtual environment
```bash
python3 -m venv pose_analysis_env
source pose_analysis_env/bin/activate
pip install --upgrade pip
pip install -r requirements_simple.txt
```

### Ubuntu/Debian

#### Install system dependencies
```bash
sudo apt update
sudo apt install python3-dev python3-pip cmake protobuf-compiler libprotobuf-dev
sudo apt install python3-pyqt5 python3-pyqt5-dev
```

#### Create virtual environment
```bash
python3 -m venv pose_analysis_env
source pose_analysis_env/bin/activate
pip install --upgrade pip
pip install -r requirements_simple.txt
```

### Windows

#### Install Visual Studio Build Tools
1. Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. Install with "C++ build tools" workload
3. Restart command prompt

#### Create virtual environment
```cmd
python -m venv pose_analysis_env
pose_analysis_env\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements_simple.txt
```

## Alternative Installation Methods

### Method 1: Use conda (Recommended)

```bash
# Create new environment
conda create -n pose_analysis python=3.9
conda activate pose_analysis

# Install packages
conda install numpy opencv matplotlib pandas
conda install -c conda-forge mediapipe
pip install PyQt5
```

### Method 2: Use Docker

```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    cmake \
    protobuf-compiler \
    libprotobuf-dev \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
COPY requirements_simple.txt .
RUN pip install -r requirements_simple.txt

# Copy application
COPY . /app
WORKDIR /app

# Run application
CMD ["python", "run_qt5_app.py"]
```

### Method 3: Use pip with specific flags

```bash
# Install with no cache and no dependencies
pip install --no-cache-dir --no-deps numpy
pip install --no-cache-dir --no-deps opencv-python
pip install --no-cache-dir --no-deps matplotlib
pip install --no-cache-dir --no-deps pandas
pip install --no-cache-dir --no-deps PyQt5
pip install --no-cache-dir --no-deps mediapipe
```

## Testing Installation

### Run the test script
```bash
python test_installation.py
```

### Manual verification
```python
# Test each import
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from PyQt5.QtWidgets import QApplication
import mediapipe as mp

print("All imports successful!")
```

## Common Runtime Issues

### 1. "No module named 'cv2'"
**Solution**: Install opencv-python
```bash
pip install opencv-python
```

### 2. "No module named 'PyQt5'"
**Solution**: Install PyQt5
```bash
pip install PyQt5
```

### 3. "MediaPipe not found"
**Solution**: Install MediaPipe with system dependencies
```bash
# Install system dependencies first
brew install cmake protobuf  # macOS
sudo apt install cmake protobuf-compiler  # Ubuntu

# Then install MediaPipe
pip install mediapipe
```

### 4. "Matplotlib backend error"
**Solution**: Set backend explicitly
```python
import matplotlib
matplotlib.use('Qt5Agg')
```

## Getting Help

### Check system information
```bash
python --version
pip --version
python -c "import sys; print(sys.platform)"
```

### Check installed packages
```bash
pip list
```

### Check for conflicts
```bash
pip check
```

### Reset environment
```bash
# Remove virtual environment
rm -rf pose_analysis_env

# Create new one
python -m venv pose_analysis_env
source pose_analysis_env/bin/activate  # Linux/macOS
# or
pose_analysis_env\Scripts\activate  # Windows

# Install packages
pip install -r requirements_simple.txt
```

## Still Having Issues?

1. **Check Python version**: Must be 3.7+
2. **Update pip**: `python -m pip install --upgrade pip`
3. **Use virtual environment**: Isolate dependencies
4. **Install system dependencies**: Required for some packages
5. **Try conda**: Often more reliable for complex packages
6. **Check error messages**: Look for specific missing dependencies

## Quick Fix Commands

```bash
# Complete reset and reinstall
rm -rf pose_analysis_env
python -m venv pose_analysis_env
source pose_analysis_env/bin/activate
pip install --upgrade pip
python setup_environment.py
```
