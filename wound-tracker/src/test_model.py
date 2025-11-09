import torch
import cv2
import segmentation_models_pytorch as smp
import numpy as np
import os
from pathlib import Path

def load_model(model_path):
    """Load the trained U-Net model"""
    print(f"🔍 Loading model from: {model_path}")
    
    try:
        # Create model with exact same architecture as training
        model = smp.Unet(
            encoder_name="resnet34", 
            in_channels=3, 
            classes=1, 
            encoder_weights="imagenet"
        )
        
        # Load state dict
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        print(f"✅ Model loaded successfully")
        return model
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def preprocess_image(image_path):
    """
    Preprocess image exactly like your training data
    """
    print(f"🔍 Preprocessing image: {image_path}")
    
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Could not load image")
            return None, None
            
        print(f"✅ Image loaded: {img.shape}")
        original_size = img.shape[:2]
        
        # Resize to match training size (256x256 from your preprocessing)
        img_resized = cv2.resize(img, (256, 256))
        
        # Convert BGR to RGB and normalize like training
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype('float32') / 255.0
        
        # Apply same normalization as training
        # Mean and std from ImageNet (used in your training)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std
        
        # Convert to tensor format (CHW)
        img_tensor = torch.tensor(np.transpose(img_normalized, (2, 0, 1)), dtype=torch.float32)
        img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
        
        print(f"✅ Image preprocessed: {img_tensor.shape}")
        return img_tensor, original_size
        
    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def postprocess_mask(pred_mask, original_size, threshold=0.5):
    """Post-process prediction mask"""
    try:
        # Apply sigmoid if not already applied
        if pred_mask.max() > 1:
            pred_mask = torch.sigmoid(torch.tensor(pred_mask)).numpy()
        
        # Apply threshold
        binary_mask = (pred_mask > threshold).astype(np.uint8) * 255
        
        # Resize to original size
        if binary_mask.shape != original_size:
            binary_mask = cv2.resize(binary_mask, (original_size[1], original_size[0]))
            
        return binary_mask
        
    except Exception as e:
        print(f"❌ Error in postprocessing: {e}")
        return None

def save_results(original_img_path, binary_mask, output_dir="static/outputs"):
    """Save mask and overlay"""
    try:
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Get filename
        base_name = Path(original_img_path).stem
        
        # Save mask
        mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
        cv2.imwrite(mask_path, binary_mask)
        print(f"✅ Mask saved: {mask_path}")
        
        # Create overlay
        original_img = cv2.imread(original_img_path)
        if original_img is not None:
            # Resize original to match mask if needed
            if original_img.shape[:2] != binary_mask.shape[:2]:
                original_img = cv2.resize(original_img, (binary_mask.shape[1], binary_mask.shape[0]))
            
            # Create colored overlay
            overlay = original_img.copy()
            red_mask = np.zeros_like(original_img)
            red_mask[:, :, 2] = binary_mask  # Red channel
            
            # Blend images
            overlay = cv2.addWeighted(original_img, 0.7, red_mask, 0.3, 0)
            
            overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
            cv2.imwrite(overlay_path, overlay)
            print(f"✅ Overlay saved: {overlay_path}")
        
        return mask_path
        
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        return None

def analyze_wound_image(image_path):
    """
    Main analysis function for Flask app
    """
    print(f"\n🔥 Starting analysis for: {image_path}")
    
    try:
        # Step 1: Find and load model
        possible_model_paths = [
            "models/unet_wound.pth",
            "../models/unet_wound.pth", 
            "src/models/unet_wound.pth",
            "./models/unet_wound.pth"
        ]
        
        model = None
        model_path = None
        
        for path in possible_model_paths:
            if os.path.exists(path):
                print(f"🔍 Found model at: {path}")
                model = load_model(path)
                if model is not None:
                    model_path = path
                    break
        
        if model is None:
            print("❌ Could not load model from any location")
            print("Checked paths:", possible_model_paths)
            return None
        
        # Step 2: Preprocess image
        img_tensor, original_size = preprocess_image(image_path)
        if img_tensor is None:
            return None
        
        # Step 3: Run inference
        print("🧠 Running inference...")
        with torch.no_grad():
            prediction = model(img_tensor)
            pred_mask = torch.sigmoid(prediction).squeeze().cpu().numpy()
        
        print(f"✅ Inference complete. Prediction range: [{pred_mask.min():.3f}, {pred_mask.max():.3f}]")
        
        # Step 4: Post-process
        binary_mask = postprocess_mask(pred_mask, original_size)
        if binary_mask is None:
            return None
        
        # Step 5: Calculate metrics
        wound_pixels = np.sum(binary_mask > 128)  # Count white pixels
        total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
        wound_percentage = (wound_pixels / total_pixels) * 100
        
        print(f"📊 Wound area: {wound_percentage:.2f}%")
        
        # Step 6: Save results
        mask_path = save_results(image_path, binary_mask)
        if mask_path is None:
            return None
        
        # Return results
        results = {
            'wound_percentage': round(wound_percentage, 2),
            'healthy_percentage': round(100 - wound_percentage, 2),
            'prediction_confidence': round(float(pred_mask.max()), 3),
            'original_size': original_size,
            'mask_path': mask_path
        }
        
        print(f"🎉 Analysis complete: {results}")
        return results
        
    except Exception as e:
        print(f"❌ CRITICAL ERROR in analysis:")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def main(image_path=None):
    """Test function"""
    if image_path is None:
        # Look for test images
        test_paths = [
            "../data/processed/images/test_images_copy/fusc_0001.png",
            "../data/images/",
            "test_image.png"
        ]
        
        for path in test_paths:
            if os.path.exists(path):
                if os.path.isdir(path):
                    # Get first image from directory
                    for file in os.listdir(path):
                        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            image_path = os.path.join(path, file)
                            break
                else:
                    image_path = path
                break
    
    if image_path is None:
        print("❌ No test image found")
        return None
        
    return analyze_wound_image(image_path)

if __name__ == "__main__":
    print("🧪 Testing wound analysis...")
    results = main()
    if results:
        print("🎉 Test successful!")
    else:
        print("❌ Test failed!")