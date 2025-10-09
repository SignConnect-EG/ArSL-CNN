#
# File: train_model.py (Robust version)
#
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

DATA_PATH = os.path.join('ArSL_Data')

# --- Check if data exists ---
if not os.path.exists(DATA_PATH):
    print(f"ERROR: Data folder '{DATA_PATH}' not found.")
    print("Please run 'collect_data.py' first.")
    exit()

# --- Dynamically determine signs from folders ---
detected_signs = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]
detected_signs.sort()  # Sort them to ensure consistent order

if not detected_signs:
    print("ERROR: No sign folders found inside 'ArSL_Data'.")
    exit()

print(f"Found data for the following signs: {detected_signs}")

# Create the label map based on what was found
label_map = {label: num for num, label in enumerate(detected_signs)}

sequences, labels = [], []
sequence_length = 30

print("Loading and validating data...")

for sign in detected_signs:
    sign_path = os.path.join(DATA_PATH, sign)
    avail_sequences = [f for f in os.listdir(sign_path) if f.isdigit()]

    loaded_count = 0
    for seq_name in avail_sequences:
        window = []
        complete_sequence = True

        for frame_num in range(sequence_length):
            frame_path = os.path.join(sign_path, seq_name, f"{frame_num}.npy")
            if os.path.exists(frame_path):
                res = np.load(frame_path)
                window.append(res)
            else:
                complete_sequence = False
                break

        if complete_sequence:
            sequences.append(np.array(window).flatten())
            labels.append(label_map[sign])
            loaded_count += 1

    print(f" - Loaded {loaded_count} complete sequences for '{sign}'.")

if not sequences:
    print("ERROR: No complete sequences (30 frames) were found for any sign.")
    exit()

# --- Proceed with training ---
X = np.array(sequences)
y = np.array(labels)

print(f"Total Training Data shape: {X.shape}")

try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
except ValueError:
    print("Warning: Not enough data to stratify split. Doing random split.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Training the model (this might take a moment)...")
model.fit(X_train, y_train)
print("Model training complete.")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%")

# --- Save Model and the Label Order ---
save_data = {
    'model': model,
    'signs': np.array(detected_signs)  # Save the list of signs we actually trained on
}

with open('ar_sign_language_model.pkl', 'wb') as f:
    pickle.dump(save_data, f)

print("Model and label data saved as 'ar_sign_language_model.pkl'")