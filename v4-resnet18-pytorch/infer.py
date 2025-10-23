import cv2
import torch
import numpy as np
import yaml
import os
import time
from PIL import Image, ImageDraw, ImageFont 

# Import model components (assuming train.py created the best_arsl_cnn_model.pth)
from model import ResNet18Model 
from dataset import VAL_TRANSFORMS

# Define paths
MODEL_WEIGHTS_PATH = 'best_arsl_cnn_model.pth'
YAML_CONFIG_PATH = 'data/sign.yaml'

# --- UTILITY FUNCTIONS ---

def load_model_and_config(model_path, yaml_file):
    """Loads the trained model and configuration."""
    with open(yaml_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    num_classes = config['nc']
    class_names = config['names']
    
    # CUDA PREFERENCE
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    model = ResNet18Model(num_classes=num_classes).to(device)
    
    # Load trained weights: Setting weights_only=True
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval() # Set model to evaluation mode
    
    return model, class_names, device

def preprocess_frame(frame, transform):
    """Applies necessary transformations to the video frame for model input."""
    # Convert from BGR (OpenCV format) to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Convert to PIL Image
    pil_img = Image.fromarray(rgb_frame)
    # Apply transformations (resize 416x416, ToTensor, Normalize)
    input_tensor = transform(pil_img)
    # Add batch dimension
    input_batch = input_tensor.unsqueeze(0)
    return input_batch

def predict_sign(model, input_batch, class_names, device):
    """Passes the frame through the model and gets the classification."""
    input_batch = input_batch.to(device)
    with torch.no_grad():
        output = model(input_batch)
    
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_prob, top_class_idx = torch.topk(probabilities, 1)
    
    predicted_class_name = class_names[top_class_idx.item()]
    confidence = top_prob.item()
    
    return predicted_class_name, confidence

# --- MAIN REAL-TIME LOOP ---

def run_realtime_recognition():
    """Runs real-time sign language recognition, relying on console output."""
    
    try:
        model, class_names, device = load_model_and_config(MODEL_WEIGHTS_PATH, YAML_CONFIG_PATH)
        print(f"Model loaded successfully on {device}. Best Accuracy: 90.02%")
    except FileNotFoundError:
        print(f"ERROR: Weights '{MODEL_WEIGHTS_PATH}' not found. Run 'train.py' first.")
        return
    except Exception as e:
        print(f"AN UNEXPECTED ERROR occurred during model loading: {e}")
        return
    
    transform = VAL_TRANSFORMS

    # Open webcam (0 is usually the default laptop camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check if another app is using the camera.")
        return

    # Configuration for video processing
    ROI_SIZE = 416 
    
    # Read one frame to determine native camera resolution
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to grab initial frame for resolution check.")
        cap.release()
        return

    frame_h, frame_w, _ = frame.shape
    
    # Calculate ROI coordinates based on center and ROI_SIZE
    roi_x_start = int((frame_w - ROI_SIZE) / 2)
    roi_y_start = int((frame_h - ROI_SIZE) / 2)
    
    # Ensure camera resolution is sufficient
    if roi_x_start < 0 or roi_y_start < 0:
        print("\n=======================================================")
        print(f"ERROR: Camera resolution ({frame_w}x{frame_h}) is too low.")
        print(f"Model requires a 416x416 area, but minimum resolution should be > 416x416.")
        print("=======================================================")
        cap.release()
        return

    print("\n=======================================================")
    print("        *** FINAL CONSOLE MODE ***")
    print("=======================================================")
    print(f"Camera Resolution Detected: {frame_w}x{frame_h}")
    print(f"Model ROI Area (Center of screen):")
    print(f"Start X (left): {roi_x_start}, Start Y (top): {roi_y_start}")
    print(f"End X (right): {roi_x_start + ROI_SIZE}, End Y (bottom): {roi_y_start + ROI_SIZE}")
    print("-------------------------------------------------------")
    print("ACTION: Center your hand roughly in the middle of your physical laptop screen.")
    print("Press Ctrl+C to exit.")
    print("=======================================================")

    # Frame processing loop
    while True:
        try:
            # Sleep briefly to control FPS and reduce CPU usage
            time.sleep(0.1) 
            
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # Mirror effect 
            frame = cv2.flip(frame, 1)
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # Crop the ROI 
            # Note: We use the pre-calculated coordinates
            roi_area = (roi_x_start, roi_y_start, roi_x_start + ROI_SIZE, roi_y_start + ROI_SIZE)
            roi_img = pil_img.crop(roi_area)

            # Prediction
            processed_input = cv2.cvtColor(np.array(roi_img), cv2.COLOR_RGB2BGR)
            input_batch = preprocess_frame(processed_input, transform)
            predicted_name, confidence = predict_sign(model, input_batch, class_names, device)
            
            # Print stable, high-confidence results to the console
            if confidence > 0.90: 
                print(f"Sign Detected: {predicted_name} (Confidence: {confidence*100:.1f}%)")

        except KeyboardInterrupt:
            break
        except Exception as e:
            # We catch general exceptions here to prevent the console from crashing immediately
            print(f"[RUNTIME ERROR] An error occurred: {e}")
            break


    # Cleanup
    cap.release()

if __name__ == '__main__':
    run_realtime_recognition()
