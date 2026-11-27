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

## Result

The released `lstm_model.h5` scores **4.6%** on its 20% test split (282 sequences, 32 classes). Random guessing would give 3.1%.

## What went wrong (and why this version is still useful)

We kept this version because its failure is a useful lesson:

- **MediaPipe found no hand in 97.96% of the converted ArASL2018 images (41,377 of 42,240).** The images are 64 × 64 grayscale close-ups, which MediaPipe Hands was not designed for. Every missed frame was saved as 63 zeros, so the LSTM trained almost entirely on empty input. The original script gave no warning; `convert_dataset.py` now prints the share of images where no hand was found.
- **There is no motion.** ArASL2018 has single still photos, so a "sequence" here is 30 different photos of 30 different moments stacked together. An LSTM cannot learn anything temporal from that.

**Lesson:** always check what your feature extractor actually produces before training. That led to v3: classify the image directly with a CNN.

## Help

Questions or need help? Email [info@signconnect.digital](mailto:info@signconnect.digital) or [amrbedir@std.mans.edu.eg](mailto:amrbedir@std.mans.edu.eg), or open an issue. See the [main README](../README.md) for the full project.
