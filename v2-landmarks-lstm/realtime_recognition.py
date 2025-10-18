# File: realtime_recognition.py (LSTM INFERENCE)

import cv2
import numpy as np
import mediapipe as mp
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- 1. Load the Trained Model and Sign Names ---
model_filename = 'lstm_model.h5'
labels_filename = 'signs_labels.pkl'

try:
    model = load_model(model_filename)
    
    with open(labels_filename, 'rb') as f:
        saved_data = pickle.load(f)
        signs = saved_data['signs']

    print("LSTM Model loaded successfully.")

except Exception as e:
    print(f"Error loading model or labels: {e}")
    print("Please run the modified 'train_model.py' first.")
    exit()

# --- 2. Initialize MediaPipe and OpenCV ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# --- 3. Real-time Detection Loop ---
sequence = []
threshold = 0.80
SEQUENCE_LENGTH = 30 # Must match training length

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH:
                # Reshape for LSTM: (1, 30, 63)
                input_data = np.expand_dims(np.array(sequence), axis=0) 

                prediction = model.predict(input_data, verbose=0)[0]
                predicted_class_idx = np.argmax(prediction)
                confidence = prediction[predicted_class_idx]

                if confidence > threshold:
                    predicted_sign = signs[predicted_class_idx]
                    cv2.putText(frame, f'{predicted_sign} ({confidence * 100:.1f}%)', (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Real-time Arabic Sign Language Recognition (LSTM)', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()