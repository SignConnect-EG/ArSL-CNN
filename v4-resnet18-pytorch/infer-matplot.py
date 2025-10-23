import cv2
import torch
import numpy as np
import yaml
import os
import time
import matplotlib.pyplot as plt # Matplotlib for display
from PIL import Image
# Ensure you have installed: pip install torch torchvision numpy opencv-python matplotlib

# Import model components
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
    # Matplotlib will handle BGR to RGB conversion if we pass it RGB data
    pil_img = Image.fromarray(frame) 
    input_tensor = transform(pil_img)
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
    """Runs real-time sign language recognition using Matplotlib for display."""
    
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

    # Open webcam 
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check if another app is using the camera.")
        return

    # Configuration 
    ROI_SIZE = 416 
    
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to grab initial frame for resolution check.")
        cap.release()
        return

    frame_h, frame_w, _ = frame.shape
    
    # Calculate ROI coordinates (in the center)
    roi_x_start = int((frame_w - ROI_SIZE) / 2)
    roi_y_start = int((frame_h - ROI_SIZE) / 2)
    
    if roi_x_start < 0 or roi_y_start < 0:
        print(f"ERROR: Camera resolution ({frame_w}x{frame_h}) is too low for 416x416 ROI.")
        cap.release()
        return

    # --- Matplotlib Setup ---
    plt.ion() # Turn on interactive mode for continuous updates
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Initial display setup
    im = ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) # Initial frame (BGR to RGB)
    
    # Draw ROI box outline on the Matplotlib image
    # Note: Matplotlib coordinates are often relative to the image size
    ax.add_patch(plt.Rectangle((roi_x_start, roi_y_start), ROI_SIZE, ROI_SIZE,
                                 edgecolor='red', facecolor='none', linewidth=3, linestyle='--'))
    
    ax.set_title("Arabic Sign Recognition (Matplotlib Display)")
    plt.show(block=False) 
    
    print("\n=======================================================")
    print("        *** MATPLOTLIB LIVE MODE ***")
    print("=======================================================")
    print(f"Camera Resolution: {frame_w}x{frame_h}. ROI: 416x416 (Center)")
    print("ACTION: Hold your sign inside the red box.")
    print("Close the Matplotlib window to exit.")
    print("=======================================================")


    # Frame processing loop
    # FIX: Use figure number check instead of fig.num property to prevent AttributeError
    while fig.canvas.manager.window is not None: 
        try:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # Mirror effect (Matplotlib displays arrays as-is, so flip the array)
            frame = cv2.flip(frame, 1)
            
            # Convert BGR (OpenCV) to RGB (Matplotlib/PIL)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Crop the ROI (using numpy slicing for efficiency in Matplotlib loop)
            # Note: We keep the image in numpy/cv2 format until the prediction
            roi_img_cv2 = frame[roi_y_start : roi_y_start + ROI_SIZE, roi_x_start : roi_x_start + ROI_SIZE]

            # Prediction
            input_batch = preprocess_frame(cv2.cvtColor(roi_img_cv2, cv2.COLOR_BGR2RGB), transform)
            predicted_name, confidence = predict_sign(model, input_batch, class_names, device)
            
            # --- Update Matplotlib Display ---
            im.set_data(rgb_frame) # Update the displayed image data

            # Update title with prediction
            if confidence > 0.90: 
                title_text = f"Sign Detected: {predicted_name} ({confidence*100:.1f}%)"
            else:
                title_text = "Waiting for clear sign..."

            ax.set_title(title_text, color='green' if confidence > 0.90 else 'red')
            
            # Update the plot to show the new frame
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

            plt.pause(0.01) # Small pause necessary for Matplotlib to refresh

        except Exception as e:
            print(f"[RUNTIME ERROR] An error occurred: {e}")
            break
        except KeyboardInterrupt:
            break


    # Cleanup
    cap.release()
    plt.close('all')

if __name__ == '__main__':
    run_realtime_recognition()
