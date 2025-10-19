# v3 — CNN from scratch (Keras)

The first image-based model. It classifies the hand image directly instead of going through landmarks.

## Model

Trained on **ArASL2018** (54,049 grayscale images, 32 classes) resized to 64 × 64, with an 80/20 train/validation split:

```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool
→ Flatten → Dense(128) → Dropout(0.3) → Dense(32, softmax)
```

Adam, categorical cross-entropy, 25 epochs. `train_model.py` saves `arabic_sign_model.h5` and `class_labels.txt` and plots the accuracy curves.

## Real-time scripts

- **`realtime_recognition.py`** — classifies a fixed 300 × 300 box in the webcam frame.
- **`realtime_recognition_handdetect.py`** — uses MediaPipe Hands to find the hand, crops around it (40 px margin) and classifies only the hand. The box follows the hand.

## Data

Download ArASL2018 ([Latif et al., *Data in Brief*, 2019](https://doi.org/10.1016/j.dib.2019.103777)) and extract it so each class is a folder inside `ArASL_Database/`.

## Run

```bash
pip install -r requirements.txt
python train_model.py
python realtime_recognition_handdetect.py   # press Q to quit
```

## What we learned

A small CNN on 64 × 64 grayscale lab photos does not generalise well to real webcam frames (colour, lighting, backgrounds). That led to v4: transfer learning from a pre-trained ResNet-18 on larger colour images.
