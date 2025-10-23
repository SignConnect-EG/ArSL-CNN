# v4 — ResNet-18 transfer learning (PyTorch)

The final and best model: a ResNet-18 pre-trained on ImageNet, fine-tuned to classify the 32 Arabic Sign Language letters from colour webcam images.

**Best validation accuracy: 90.02%** (32 classes, 4,246 validation images).

<p align="center">
  <img src="../docs/demo-alif.jpg" width="45%" alt="Live demo detecting the Alif sign">
  <img src="../docs/demo-ba.jpg" width="45%" alt="Live demo detecting the Ba sign">
</p>

## How it works

| Part | Details |
|---|---|
| Backbone | ResNet-18 pre-trained on ImageNet |
| Fine-tuning | `layer3`, `layer4` and a new 32-way `fc` head are trained; earlier layers stay frozen |
| Input | 416 × 416 RGB, ImageNet normalisation |
| Augmentation | random rotation (±15°), horizontal flip, brightness/contrast jitter |
| Training | Adam (lr = 1e-4), cross-entropy, `ReduceLROnPlateau` (×0.5 after 3 flat epochs), early stopping (patience 5), up to 40 epochs |
| Inference | the centre 416 × 416 area of the webcam frame is cropped and classified; predictions above 90% confidence are shown |

## Files

```
├── model.py            # ResNet18Model: ResNet-18 + new 32-class head
├── dataset.py          # ArSLDataset + train/val transforms
├── train.py            # training loop, LR scheduler, early stopping, saves best weights
├── infer.py            # real-time webcam recognition, prints results to the console
├── infer-matplot.py    # real-time webcam recognition with a live Matplotlib window
└── data/
    ├── sign.yaml       # class count and names
    ├── train.txt       # 9,955 training image paths
    ├── val.txt         # 4,246 validation image paths
    └── sign_data/      # images/ and labels/ (not in the repo, see below)
```

## Setup

Python 3.10 was used. A CUDA GPU is recommended for training; inference also runs on CPU.

```bash
pip install -r requirements.txt
```

For a CUDA build of PyTorch, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/).

**Weights:** download `best_arsl_cnn_model.pth` from the repository's [latest release](../../../releases/latest) and put it in this folder.

**Dataset** (only needed for training): 14,201 colour images (~860 MB), not stored in the repo. Place them like this:

```
data/sign_data/images/<id>_<age>_<gender>_<class>_<n>.jpg
data/sign_data/labels/<same name>.txt
```

The class is read from the file name (for example `1001_46_F_ain_0.jpg` → `ain`), so names must keep that pattern.

## Run

Run the scripts from inside this folder.

```bash
python infer-matplot.py   # live camera window, hold the sign inside the red box
python infer.py           # console only, Ctrl+C to stop
python train.py           # train / continue fine-tuning from best_arsl_cnn_model.pth
```

The camera must be at least 416 × 416; the scripts use webcam `0`.
