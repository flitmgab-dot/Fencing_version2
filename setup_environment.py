#!/usr/bin/env python3
"""
Environment setup script for Pose Analysis Studio
Handles system dependencies and package installation
"""

import subprocess
import sys
import os
import platform

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7+ is required. Current version:", f"{version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_system_dependencies():
    """Install system dependencies based on OS."""
    system = platform.system().lower()
    
    print(f"🔧 Installing system dependencies for {system}...")
    
    if system == "darwin":  # macOS
        try:
            # Check if Homebrew is installed
            subprocess.run(["brew", "--version"], check=True, capture_output=True)
            print("✅ Homebrew found")
            
            # Install system dependencies
            packages = ["cmake", "protobuf"]
            for package in packages:
                print(f"Installing {package}...")
                subprocess.run(["brew", "install", package], check=True)
                
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("⚠️ Homebrew not found. Please install system dependencies manually:")
            print("   brew install cmake protobuf")
            return False
    
    elif system == "linux":
        try:
            # Try apt (Ubuntu/Debian)
            subprocess.run(["apt", "--version"], check=True, capture_output=True)
            packages = ["cmake", "protobuf-compiler", "libprotobuf-dev", "python3-dev"]
            for package in packages:
                print(f"Installing {package}...")
                subprocess.run(["sudo", "apt", "install", "-y", package], check=True)
                
        except (subprocess.CalledProcessError, FileNotFoundError):
            try:
                # Try yum (CentOS/RHEL)
                subprocess.run(["yum", "--version"], check=True, capture_output=True)
                packages = ["cmake", "protobuf", "protobuf-devel", "python3-devel"]
                for package in packages:
                    print(f"Installing {package}...")
                    subprocess.run(["sudo", "yum", "install", "-y", package], check=True)
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("⚠️ Package manager not found. Please install system dependencies manually:")
                print("   sudo apt install cmake protobuf-compiler libprotobuf-dev python3-dev")
                return False
    
    elif system == "windows":
        print("⚠️ Windows users: Please install Visual Studio Build Tools manually")
        print("   Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/")
        return False
    
    return True

def upgrade_pip():
    """Upgrade pip to latest version."""
    print("🔄 Upgrading pip...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=True)
        print("✅ Pip upgraded successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to upgrade pip: {e}")
        return False

def install_packages():
    """Install Python packages with error handling."""
    print("📦 Installing Python packages...")
    
    # Install packages one by one to handle errors better
    packages = [
        "numpy>=1.21.0",
        "opencv-python>=4.5.0", 
        "matplotlib>=3.5.0",
        "pandas>=1.3.0",
        "PyQt5>=5.15.0",
        "mediapipe>=0.10.0"
    ]
    
    failed_packages = []
    
    for package in packages:
        print(f"Installing {package}...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                          check=True, capture_output=True)
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            failed_packages.append(package)
    
    if failed_packages:
        print(f"\n⚠️ Failed to install: {', '.join(failed_packages)}")
        print("Trying alternative installation methods...")
        
        # Try installing with different flags
        for package in failed_packages:
            print(f"Retrying {package} with --no-cache-dir...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", 
                              "--upgrade", package], check=True)
                print(f"✅ {package} installed successfully")
                failed_packages.remove(package)
            except subprocess.CalledProcessError:
                print(f"❌ Still failed to install {package}")
    
    return len(failed_packages) == 0

def verify_installation():
    """Verify that all packages can be imported."""
    print("🔍 Verifying installation...")
    
    packages_to_test = [
        ("numpy", "import numpy"),
        ("cv2", "import cv2"),
        ("matplotlib", "import matplotlib"),
        ("pandas", "import pandas"),
        ("PyQt5", "import PyQt5"),
        ("mediapipe", "import mediapipe")
    ]
    
    failed_imports = []
    
    for package_name, import_statement in packages_to_test:
        try:
            exec(import_statement)
            print(f"✅ {package_name} imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import {package_name}: {e}")
            failed_imports.append(package_name)
    
    return len(failed_imports) == 0, failed_imports

def create_test_script():
    """Create a test script to verify the installation."""
    test_script = '''#!/usr/bin/env python3
"""
Test script to verify Pose Analysis Studio installation
"""

def test_imports():
    """Test all required imports."""
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✅ Matplotlib imported successfully")
    except ImportError as e:
        print(f"❌ Matplotlib import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✅ Pandas imported successfully")
    except ImportError as e:
        print(f"❌ Pandas import failed: {e}")
        return False
    
    try:
        from PyQt5.QtWidgets import QApplication
        print("✅ PyQt5 imported successfully")
    except ImportError as e:
        print(f"❌ PyQt5 import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print("✅ MediaPipe imported successfully")
    except ImportError as e:
        print(f"❌ MediaPipe import failed: {e}")
        return False
    
    return True

def test_mediapipe():
    """Test MediaPipe pose detection."""
    try:
        import mediapipe as mp
        import numpy as np
        
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
        print("✅ MediaPipe pose detection initialized successfully")
        return True
    except Exception as e:
        print(f"❌ MediaPipe test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Pose Analysis Studio Installation")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("❌ Import tests failed")
        return False
    
    # Test MediaPipe
    if not test_mediapipe():
        print("❌ MediaPipe test failed")
        return False
    
    print("✅ All tests passed! Installation successful.")
    return True

if __name__ == "__main__":
    main()
'''
    
    with open("test_installation.py", "w") as f:
        f.write(test_script)
    
    print("📝 Created test_installation.py")

def main():
    """Main setup function."""
    print("🚀 Pose Analysis Studio - Environment Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install system dependencies
    if not install_system_dependencies():
        print("⚠️ System dependency installation failed, but continuing...")
    
    # Upgrade pip
    if not upgrade_pip():
        print("⚠️ Pip upgrade failed, but continuing...")
    
    # Install packages
    if not install_packages():
        print("❌ Package installation failed")
        return False
    
    # Verify installation
    success, failed_imports = verify_installation()
    if not success:
        print(f"❌ Installation verification failed. Failed imports: {failed_imports}")
        return False
    
    # Create test script
    create_test_script()
    
    print("\n✅ Environment setup completed successfully!")
    print("Run 'python test_installation.py' to verify the installation")
    print("Run 'python run_qt5_app.py' to start the applications")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
