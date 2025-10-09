#
# File: realtime_recognition.py (Updated to load labels dynamically)
#
import cv2
import numpy as np
import mediapipe as mp
import pickle

# --- 1. Load the Trained Model and Sign Names ---
model_filename = 'ar_sign_language_model.pkl'

try:
    with open(model_filename, 'rb') as f:
        saved_data = pickle.load(f)
        model = saved_data['model']
        signs = saved_data['signs']

    print("Model loaded successfully.")
    print(f"Recognizing the following signs: {signs}")

except FileNotFoundError:
    print(f"Error: Model file '{model_filename}' not found.")
    print("Please run 'train_model.py' first.")
    exit()
except KeyError:
    print("Error: Model file format is outdated.")
    print("Please re-run 'train_model.py' to update the file.")
    exit()

# --- 2. Initialize MediaPipe and OpenCV ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# --- 3. Real-time Detection Loop ---
sequence = []
threshold = 0.80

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
            sequence = sequence[-30:]

            if len(sequence) == 30:
                input_data = np.expand_dims(np.array(sequence).flatten(), axis=0)

                prediction = model.predict_proba(input_data)[0]
                predicted_class_idx = np.argmax(prediction)
                confidence = prediction[predicted_class_idx]

                if confidence > threshold:
                    predicted_sign = signs[predicted_class_idx]
                    cv2.putText(frame, f'{predicted_sign} ({confidence * 100:.1f}%)', (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Real-time Arabic Sign Language Recognition', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()