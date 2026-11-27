# v1 — Hand landmarks + Random Forest

The first prototype. Instead of looking at raw pixels, it uses [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) to extract the 21 hand landmarks (x, y, z) from every webcam frame, records 30-frame sequences, and classifies them with a scikit-learn Random Forest.

## Pipeline

1. **`collect_data.py`** — records your own data from the webcam. For each sign it shows a menu: `A` adds 30 new sequences, `S` skips the sign, `Q` quits. Every sequence is 30 frames, each saved as a 63-value `.npy` file (21 landmarks × 3).
2. **`train_model.py`** — loads every complete sequence, flattens it to 1,890 features, trains a `RandomForestClassifier(n_estimators=100)` on an 80/20 split and saves `ar_sign_language_model.pkl` (model + sign names).
3. **`realtime_recognition.py`** — keeps a sliding window of the last 30 frames and shows the predicted sign when confidence is above 80%.

## Data

`ArSL_Data/` holds the sequences recorded with `collect_data.py`: 30 sequences each for **Alif, Ba and Ta**. The other 7 sign folders (Tha, Jeem, Ha, Kha, Dal, Dhal, Ra) are empty and can be filled by running the collector again.

## Run

```bash
pip install -r requirements.txt
python collect_data.py        # optional: record more data
python train_model.py
python realtime_recognition.py   # press Q to quit
```

A trained `ar_sign_language_model.pkl` is attached to the repository's GitHub Release.

## Result

Re-running `train_model.py` on the included data gives **100%** on the 20% test split. That split is only 18 sequences from 3 self-recorded signs, so the number shows the pipeline works, not that the model generalises.

## What we learned

Landmarks are light and fast, but recording enough data by hand for all 32 letters is slow. That led to v2, which builds landmark data from a public image dataset.

## Help

Questions or need help? Email [info@signconnect.digital](mailto:info@signconnect.digital) or [amrbedir@std.mans.edu.eg](mailto:amrbedir@std.mans.edu.eg), or open an issue. See the [main README](../README.md) for the full project.
