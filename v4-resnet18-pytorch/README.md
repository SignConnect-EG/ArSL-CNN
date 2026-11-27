# v4 — ResNet-18 transfer learning (PyTorch)

The final and best model: a ResNet-18 pre-trained on ImageNet, fine-tuned to classify the 32 Arabic Sign Language letters from colour webcam images.

**Validation accuracy: 90.02%**, macro F1 0.899, measured on **15 signers who are not in the training set** (4,247 images).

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
| Augmentation | random rotation (±15°), horizontal flip, brightness/contrast jitter (0.1) |
| Optimiser | Adam, learning rate 1e-4, batch size 32 |
| Scheduler | `ReduceLROnPlateau` on validation accuracy (×0.5 after 3 epochs without improvement) |
| Early stopping | patience 5, up to 40 epochs; the best epoch is saved to `best_arsl_cnn_model.pth` |
| Inference | the centre 416 × 416 area of the webcam frame is cropped and classified; predictions above 90% confidence are shown |

## Files

```
├── model.py            # ResNet18Model: ResNet-18 + new 32-class head
├── dataset.py          # ArSLDataset + train/val transforms
├── train.py            # training loop, LR scheduler, early stopping, saves best weights
├── evaluate.py         # accuracy, macro F1, per-class accuracy, confusion matrix
├── infer.py            # real-time webcam recognition, prints results to the console
├── infer-matplot.py    # real-time webcam recognition with a live Matplotlib window
└── data/
    ├── sign.yaml       # class count and names
    ├── train.txt       # 9,955 training images (35 signers)
    ├── val.txt         # 4,247 validation images (15 other signers)
    └── sign_data/      # images/ and labels/ from ArSL21L (not in the repo, see below)
```

## Setup

Python 3.10 was used. A CUDA GPU is recommended for training; inference also runs on CPU.

```bash
pip install -r requirements.txt
```

For a CUDA build of PyTorch, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/).

**Weights:** download `best_arsl_cnn_model.pth` from the repository's [latest release](../../../releases/latest) and put it in this folder.

**Dataset** (only needed for training and `evaluate.py`): [ArSL21L](https://data.mendeley.com/datasets/8hrn3bvdvk/1), 14,202 colour images of 32 letters from 50 signers (~860 MB, CC BY 4.0). Place it like this:

```
data/sign_data/images/<signer>_<age>_<F|M>_<letter>_<n>.jpg
data/sign_data/labels/<same name>.txt      # YOLO bounding boxes (not used by this model)
```

The class is read from the file name (for example `1001_46_F_ain_0.jpg` → `ain`), so names must keep that pattern. `train.txt` and `val.txt` list exactly which images belong to each split. No signer appears in both.

## Run

Run the scripts from inside this folder.

```bash
python infer-matplot.py   # live camera window, hold the sign inside the red box
python infer.py           # console only, Ctrl+C to stop
python evaluate.py        # reproduce the 90.02% and save confusion_matrix.png
python train.py           # train / continue fine-tuning from best_arsl_cnn_model.pth
```

The camera must give frames larger than 416 × 416; the scripts use webcam `0`.

## Results

| Metric | Value |
|---|---|
| Accuracy | 90.02% (3,823 / 4,247) |
| Macro F1 | 0.899 |
| Best classes | waw 99.2%, ain 97.7%, ghain / la / sheen / ya 97.0% |
| Hardest classes | gaaf 64.2%, dal 75.7%, fa 77.8%, bb 77.8% |
| Most common confusions | gaaf → fa (26), dha → taa (12), ta → thaa (12), dhad → saad (11), fa → saad (10) |

![Confusion matrix](../docs/v4-confusion-matrix.png)

The full per-class table is in the [main README](../README.md#v4-in-detail).

## Help

Questions or need help? Email [info@signconnect.digital](mailto:info@signconnect.digital) or [amrbedir@std.mans.edu.eg](mailto:amrbedir@std.mans.edu.eg), or open an issue. See the [main README](../README.md) for the full project.
