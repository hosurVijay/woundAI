#!/usr/bin/env python3
"""
Quick test script to verify your wound analysis setup
Run this BEFORE starting the Flask app
"""

import os
import sys
import traceback

def test_imports():
    """Test if all required packages are available"""
    print("🔍 Testing imports...")
    
    required_packages = [
        'torch',
        'cv2', 
        'segmentation_models_pytorch',
        'numpy',
        'flask'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {missing}")
        print("Install with: pip install torch opencv-python segmentation-models-pytorch flask")
        return False
    return True

def test_model_file():
    """Check if model file exists"""
    print("\n🔍 Testing model file...")
    
    possible_paths = [
        "models/unet_wound.pth",
        "../models/unet_wound.pth",
        "src/models/unet_wound.pth"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  ✅ Found model: {path} ({size_mb:.1f} MB)")
            return path
    
    print("  ❌ Model file not found in any expected location:")
    for path in possible_paths:
        print(f"    - {path}")
    return None

def test_analysis_function():
    """Test the analysis function"""
    print("\n🔍 Testing analysis function...")
    
    try:
        # Try to import the function
        from src.test_model import analyze_wound_image
        print("  ✅ Function imported successfully")
        
        # Create a dummy test image if needed
        test_image_path = create_test_image()
        if test_image_path:
            print(f"  🧪 Testing with image: {test_image_path}")
            
            # Run analysis
            result = analyze_wound_image(test_image_path)
            
            if result is not None:
                print("  ✅ Analysis completed successfully!")
                print(f"    - Wound percentage: {result['wound_percentage']}%")
                print(f"    - Confidence: {result['prediction_confidence']}")
                return True
            else:
                print("  ❌ Analysis returned None")
                return False
        else:
            print("  ⚠️  No test image available, skipping analysis test")
            return True
            
    except Exception as e:
        print(f"  ❌ Error testing analysis: {e}")
        traceback.print_exc()
        return False

def create_test_image():
    """Create a simple test image if none exists"""
    import cv2
    import numpy as np
    
    # Look for existing test images first
    test_locations = [
        "../data/processed/images/test_images_copy/",
        "../data/images/",
        "static/uploads/"
    ]
    
    for location in test_locations:
        if os.path.exists(location):
            for file in os.listdir(location):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    return os.path.join(location, file)
    
    # Create a dummy test image
    print("  📝 Creating test image...")
    os.makedirs("static/uploads", exist_ok=True)
    
    # Create a simple 256x256 test image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    test_path = "static/uploads/test_image.png"
    cv2.imwrite(test_path, test_img)
    
    return test_path

def test_flask_setup():
    """Test Flask app setup"""
    print("\n🔍 Testing Flask setup...")
    
    required_dirs = [
        "templates",
        "static",
        "static/uploads", 
        "static/outputs"
    ]
    
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"  📁 Created directory: {dir_name}")
        else:
            print(f"  ✅ Directory exists: {dir_name}")
    
    required_files = [
        "app.py",
        "templates/index.html",
        "templates/result.html"
    ]
    
    missing_files = []
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"  ✅ File exists: {file_name}")
        else:
            print(f"  ❌ File missing: {file_name}")
            missing_files.append(file_name)
    
    return len(missing_files) == 0

def main():
    """Run all tests"""
    print("🧪 WOUND ANALYZER SETUP TEST")
    print("=" * 50)
    print(f"📍 Working directory: {os.getcwd()}")
    print()
    
    # Run tests
    imports_ok = test_imports()
    model_path = test_model_file()
    flask_ok = test_flask_setup()
    analysis_ok = test_analysis_function() if imports_ok and model_path else False
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY:")
    print(f"  Imports: {'✅' if imports_ok else '❌'}")
    print(f"  Model File: {'✅' if model_path else '❌'}")
    print(f"  Flask Setup: {'✅' if flask_ok else '❌'}")
    print(f"  Analysis Function: {'✅' if analysis_ok else '❌'}")
    
    if all([imports_ok, model_path, flask_ok, analysis_ok]):
        print("\n🎉 ALL TESTS PASSED!")
        print("You can now run: python app.py")
    else:
        print("\n⚠️  SOME TESTS FAILED!")
        print("Please fix the issues above before running the Flask app.")
        
        if not imports_ok:
            print("\n💡 To fix imports:")
            print("  pip install torch opencv-python segmentation-models-pytorch flask numpy")
        
        if not model_path:
            print("\n💡 To fix model issue:")
            print("  Make sure you've trained your model and it's saved as 'models/unet_wound.pth'")
            print("  Or run your training script: python train_segmentation.py")

if __name__ == "__main__":
    main()