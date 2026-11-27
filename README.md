# ArSL-CNN — Arabic Sign Language alphabet recognition

Real-time recognition of the **32 Arabic Sign Language (ArSL) alphabet signs** from a webcam.
This repository is the AI research track behind [SignConnect](https://signconnect.digital): four versions built one after the other, each fixing what the previous one could not do, ending with a fine-tuned ResNet-18 at **90.02% validation accuracy**.

<p align="center">
  <img src="docs/demo-alif.jpg" width="45%" alt="Live demo detecting the Alif sign">
  <img src="docs/demo-ba.jpg" width="45%" alt="Live demo detecting the Ba sign">
</p>

## The four versions

| Version | Approach | Input | Model | Framework |
|---|---|---|---|---|
| [v1](v1-landmarks-random-forest) | Hand landmarks | 30 frames × 21 MediaPipe landmarks, self-recorded | Random Forest | scikit-learn |
| [v2](v2-landmarks-lstm) | Hand landmarks | Landmarks extracted from ArASL2018 images | 3-layer LSTM | TensorFlow / Keras |
| [v3](v3-cnn-keras) | Raw image | 64 × 64 grayscale (ArASL2018) | CNN from scratch | TensorFlow / Keras |
| [v4](v4-resnet18-pytorch) | Raw image | 416 × 416 colour | **ResNet-18, transfer learning** | PyTorch |

Each folder has its own README, `requirements.txt` and scripts, and runs on its own.

### Why each step

- **v1 → v2:** recording landmark data by hand for 32 letters was too slow, so v2 generated landmark data from the public ArASL2018 image dataset and moved to an LSTM.
- **v2 → v3:** the dataset is still photos, so "sequences" were not real motion; classifying the image directly with a CNN made more sense.
- **v3 → v4:** a small CNN trained on 64 × 64 grayscale lab photos did not hold up on real webcam frames. v4 uses a ResNet-18 pre-trained on ImageNet, colour images at 416 × 416 and data augmentation, and reaches 90.02%.

## Quick start (v4, the best model)

```bash
cd v4-resnet18-pytorch
pip install -r requirements.txt
# download best_arsl_cnn_model.pth from the latest release into this folder
python infer-matplot.py
```

Hold the sign inside the red box in the camera window.

## The 32 classes

`ain, al, aleff, bb, dal, dha, dhad, fa, gaaf, ghain, ha, haa, jeem, kaaf, khaa, la, laam, meem, nun, ra, saad, seen, sheen, ta, taa, thaa, thal, toot, waw, ya, yaa, zay`

![The 32 Arabic Sign Language alphabet signs](docs/arsl-32-classes.png)

## Trained models

Model files are not stored in git. They are attached to the [GitHub Release](../../releases/latest):

| File | Version |
|---|---|
| `best_arsl_cnn_model.pth` | v4 |
| `lstm_model.h5`, `signs_labels.pkl` | v2 |
| `ar_sign_language_model.pkl` | v1 |

## Datasets

- **ArASL2018** (v2, v3): 54,049 images of 32 signs. Latif, G. et al., *ArASL: Arabic Alphabets Sign Language Dataset*, Data in Brief, 2019. [doi:10.1016/j.dib.2019.103777](https://doi.org/10.1016/j.dib.2019.103777)
- **v4 dataset:** 14,201 colour images with YOLO-format labels (9,955 train / 4,246 validation).
- **v1:** landmark sequences recorded with `collect_data.py`, included in the repo.

## Author

**Amr Bedir** — SignConnect
