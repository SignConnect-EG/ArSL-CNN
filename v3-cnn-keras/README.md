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

To skip training, download `arabic_sign_model.h5` and `class_labels.txt` from the repository's GitHub Release into this folder.

## Result

| Evaluation | Accuracy |
|---|---|
| ArASL2018 training data (43,252 images) | 98.9% |
| ArASL2018 validation split (10,797 images) | **87.4%** |
| ArSL21L colour photos from v4's validation set (4,247 images, converted to 64 × 64 grayscale) | **6.2%** |

The original v3 weights from October 2025 were not saved, so the model in the release was retrained on 27 November 2026 with the unchanged `train_model.py` (25 epochs, CPU). `ImageDataGenerator(validation_split=0.2)` takes the last 20% of each class folder, so the split is not shuffled and the same signers may appear on both sides.

## What we learned

The model learns ArASL2018 well, but the gap between training (98.9%) and validation (87.4%) shows overfitting, and on real colour photos of other people it falls to 6.2%, close to random (3.1%). A small CNN trained on 64 × 64 grayscale lab photos does not transfer to real cameras. That led to v4: transfer learning from a pre-trained ResNet-18, colour images at 416 × 416, augmentation, and a split by signer.

## Help

Questions or need help? Email [info@signconnect.digital](mailto:info@signconnect.digital) or [amrbedir@std.mans.edu.eg](mailto:amrbedir@std.mans.edu.eg), or open an issue. See the [main README](../README.md) for the full project.
