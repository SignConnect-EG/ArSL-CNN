#
# File: collect_data.py (Modified for adding/skipping data)
#
import cv2
import numpy as np
import os
import mediapipe as mp


# --- Helper function to find the next available sequence number ---
def get_next_sequence_number(sign_path):
    """Checks a sign's folder and returns the next sequence number to start from."""
    if not os.path.exists(sign_path):
        return 0  # If the folder doesn't exist, start from 0

    # List all existing sequence folders (which are named as numbers)
    sequence_folders = [f for f in os.listdir(sign_path) if f.isdigit()]

    if not sequence_folders:
        return 0  # If the folder is empty, start from 0

    # Find the highest existing sequence number and return the next one
    return max([int(f) for f in sequence_folders]) + 1


# --- Main Configuration ---
DATA_PATH = os.path.join('ArSL_Data')
signs = np.array(['Alif', 'Ba', 'Ta', 'Tha', 'Jeem', 'Ha', 'Kha', 'Dal', 'Dhal', 'Ra'])
num_sequences_to_add = 30  # How many new sequences to add each time you press 'A'
sequence_length = 30

# --- Initialize MediaPipe and OpenCV ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# --- Main Loop ---
for sign in signs:
    sign_path = os.path.join(DATA_PATH, sign)
    os.makedirs(sign_path, exist_ok=True)  # Ensure base folder for the sign exists

    # --- Interactive Menu Loop ---
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        # Get the number of existing sequences
        start_sequence = get_next_sequence_number(sign_path)

        # Display menu options
        cv2.putText(frame, f'Sign: {sign.upper()}', (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f'Existing Sequences: {start_sequence}', (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "Press 'A' to Add Data", (15, 400), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, "Press 'S' to Skip", (15, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, "Press 'Q' to Quit", (450, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)

        cv2.imshow('OpenCV Feed', frame)

        # Wait for user input
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()
        elif key == ord('s'):
            start_sequence = -1  # Flag to skip collection
            break
        elif key == ord('a'):
            break  # Proceed to collection

    # If user chose to skip, continue to the next sign
    if start_sequence == -1:
        print(f"Skipping sign: {sign}")
        continue

    # --- Data Collection Logic ---
    print(f"Starting data collection for {sign} from sequence {start_sequence}...")
    end_sequence = start_sequence + num_sequences_to_add
    for sequence in range(start_sequence, end_sequence):
        # Create the folder for the new sequence
        os.makedirs(os.path.join(sign_path, str(sequence)), exist_ok=True)

        for frame_num in range(sequence_length):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            # Process frame with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Display instructions
            if frame_num == 0:
                cv2.putText(frame, 'GET READY...', (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4, cv2.LINE_AA)
                cv2.putText(frame, f'Collecting frames for {sign} - Sequence {sequence}', (15, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', frame)
                cv2.waitKey(1500)
            else:
                cv2.putText(frame, f'Collecting frames for {sign} - Sequence {sequence}', (15, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', frame)

            # Export Keypoints
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in results.multi_hand_landmarks[
                0].landmark]).flatten() if results.multi_hand_landmarks else np.zeros(21 * 3)
            npy_path = os.path.join(sign_path, str(sequence), str(frame_num))
            np.save(npy_path, keypoints)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

# Final clean-up
print("Data collection process finished.")
cap.release()
cv2.destroyAllWindows()