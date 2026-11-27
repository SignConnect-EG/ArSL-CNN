# File: convert_dataset.py
# Goal: Process static ArASL dataset images (ArASL_Database)
# and convert them into MediaPipe landmark sequences (ArSL_Data) for LSTM training.

import cv2
import numpy as np
import os
import mediapipe as mp

# --- Configuration (UPDATE THIS PATH IF NECESSARY) ---
STATIC_IMAGES_ROOT = 'ArASL_Database' 
OUTPUT_DATA_PATH = 'ArSL_Data'              
SEQUENCE_LENGTH = 30 # LSTM requires 30 frames

# --- Initialize MediaPipe ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.7)


print("Starting dataset conversion from static images to MediaPipe sequences...")

if not os.path.exists(STATIC_IMAGES_ROOT):
    print(f"ERROR: Image root folder '{STATIC_IMAGES_ROOT}' not found.")
    print("Please ensure the folder 'ArASL_Database' is in the current directory.")
    exit()

signs = [d for d in os.listdir(STATIC_IMAGES_ROOT) if os.path.isdir(os.path.join(STATIC_IMAGES_ROOT, d))]
signs.sort() 

if not signs:
    print(f"ERROR: No sign folders found inside '{STATIC_IMAGES_ROOT}'.")
    exit()

os.makedirs(OUTPUT_DATA_PATH, exist_ok=True)
total_frames = 0
frames_without_hand = 0
print(f"Found {len(signs)} signs to process...")

# Process each sign
for sign in signs:
    sign_image_path = os.path.join(STATIC_IMAGES_ROOT, sign)
    sign_output_path = os.path.join(OUTPUT_DATA_PATH, sign)
    os.makedirs(sign_output_path, exist_ok=True)
    
    image_files = [f for f in os.listdir(sign_image_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    image_files.sort()

    if not image_files: continue

    # Loop to create artificial sequences
    sequences_count = len(image_files) // SEQUENCE_LENGTH
    
    for sequence_num in range(sequences_count):
        start_index = sequence_num * SEQUENCE_LENGTH
        sequence_folder = os.path.join(sign_output_path, str(sequence_num))
        os.makedirs(sequence_folder, exist_ok=True)
        
        for frame_num in range(SEQUENCE_LENGTH):
            image_name = image_files[start_index + frame_num]
            image_path = os.path.join(sign_image_path, image_name)
            
            image = cv2.imread(image_path)
            keypoints = np.zeros(21 * 3) # Default to zeros if detection fails
            hand_found = False
            
            if image is not None:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_image)
                
                if results.multi_hand_landmarks:
                    landmarks = results.multi_hand_landmarks[0].landmark
                    keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()
                    hand_found = True

            total_frames += 1
            if not hand_found:
                frames_without_hand += 1
            
            npy_path = os.path.join(sequence_folder, str(frame_num))
            np.save(npy_path, keypoints)

    print(f" - Saved {sequences_count} complete sequences for '{sign}'.")

if total_frames:
    print(f"\nMediaPipe found no hand in {frames_without_hand}/{total_frames} images "
          f"({100 * frames_without_hand / total_frames:.1f}%). Those frames are saved as zeros.")

print("\nConversion finished. Data is ready in 'ArSL_Data' folder. ✅")