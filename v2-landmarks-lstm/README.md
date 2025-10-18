# v2 — Hand landmarks + LSTM

Same landmark idea as v1, but with a larger dataset and a deep-learning model.

## Pipeline

1. **`convert_dataset.py`** — turns the static images of the **ArASL2018** dataset (`ArASL_Database/`, 54,049 images, 32 classes) into landmark data. It runs MediaPipe Hands on every image and groups each 30 consecutive images of a class into one "sequence" in `ArSL_Data/`.
2. **`train_model.py`** — a stacked LSTM in TensorFlow/Keras:
   `LSTM(64) → LSTM(128) → LSTM(64) → Dense(64) → Dropout(0.2) → Dense(32, softmax)`,
   Adam, categorical cross-entropy, 15 epochs with early stopping. Saves `lstm_model.h5` and `signs_labels.pkl`.
3. **`realtime_recognition.py`** — sliding 30-frame window of webcam landmarks, shows the sign above 80% confidence.

## Data

Download ArASL2018 ([Latif et al., *Data in Brief*, 2019](https://doi.org/10.1016/j.dib.2019.103777)), extract it so each class is a folder inside `ArASL_Database/`, then run `convert_dataset.py`.

## Run

```bash
pip install -r requirements.txt
python convert_dataset.py
python train_model.py
python realtime_recognition.py   # press Q to quit
```

The trained `lstm_model.h5` and `signs_labels.pkl` are attached to the repository's GitHub Release.

## What we learned

ArASL2018 images are single still photos, so the "sequences" are 30 different photos stacked together rather than real motion. An LSTM adds little for static letters, and MediaPipe can struggle to find hands in small 64×64 grayscale images. That led to v3: classify the image directly with a CNN.
