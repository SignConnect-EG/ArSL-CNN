# File: train_model.py (LSTM DEEP LEARNING)

import numpy as np
import os
import pickle
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_PATH = os.path.join('ArSL_Data')

# --- Data Loading ---
if not os.path.exists(DATA_PATH):
    print(f"ERROR: Data folder '{DATA_PATH}' not found.")
    print("Please run 'convert_dataset.py' first.")
    exit()

detected_signs = [d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]
detected_signs.sort()
if not detected_signs:
    print("ERROR: No sign folders found inside 'ArSL_Data'.")
    exit()

label_map = {label: num for num, label in enumerate(detected_signs)}

sequences, labels = [], []
sequence_length = 30 # Must match convert_dataset.py

print("Loading and structuring data for LSTM...")

for sign in detected_signs:
    sign_path = os.path.join(DATA_PATH, sign)
    avail_sequences = [f for f in os.listdir(sign_path) if f.isdigit()]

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
            sequences.append(np.array(window)) # Shape: (30, 63)
            labels.append(label_map[sign])

if not sequences:
    print("ERROR: No complete sequences (30 frames) were found for any sign.")
    exit()

# --- Data Preparation ---
X = np.array(sequences) 
y = np.array(labels)

# Reshape is already handled during loading (X.shape will be: [samples, 30, 63])
num_samples, n_timesteps, n_features = X.shape 
num_classes = len(detected_signs)

# One-Hot Encoding
y = tf.keras.utils.to_categorical(y, num_classes=num_classes)

print(f"Total Training Data shape (LSTM format): {X.shape}")

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# --- Build and Train LSTM Model ---
print("Building LSTM Model...")
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(n_timesteps, n_features)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(num_classes, activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

callbacks = [
    EarlyStopping(monitor='val_categorical_accuracy', patience=5, verbose=1, restore_best_weights=True)
]

print("Training the LSTM model (Epochs: 15)...")
model.fit(X_train, y_train, epochs=15, batch_size=32, 
                    validation_data=(X_test, y_test), 
                    callbacks=callbacks)
print("Model training complete.")

# --- Save Model and Labels ---
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Model Accuracy on Test Data (LSTM): {accuracy * 100:.2f}%")

model.save('lstm_model.h5')

save_data = {
    'signs': np.array(detected_signs)
}
with open('signs_labels.pkl', 'wb') as f:
    pickle.dump(save_data, f)

print("LSTM model weights saved as 'lstm_model.h5' and label data saved as 'signs_labels.pkl'.")