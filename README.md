<h1 align="center">ArSL-CNN</h1>

<p align="center">
  <b>Real-time Arabic Sign Language alphabet recognition from a webcam: four models, from hand landmarks to transfer learning.</b>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/SignConnect-EG/ArSL-CNN/blob/main/notebooks/ArSL_CNN_Demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.10-blue.svg" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/TensorFlow-2.19-ff6f00.svg" alt="TensorFlow">
  <img src="https://img.shields.io/badge/MediaPipe-0.10.14-0097a7.svg" alt="MediaPipe">
  <a href="../../releases/latest"><img src="https://img.shields.io/github/v/release/SignConnect-EG/ArSL-CNN" alt="Latest release"></a>
</p>

<p align="center">
  <a href="README.ar.md">اقرأ بالعربية</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#contact--support">Contact</a> ·
  <a href="https://wiki.signconnect.digital/?page=arsl-cnn-arabic-sign-language-recognition">Full article on our wiki</a>
</p>

<p align="center">
  <img src="docs/demo-alif.jpg" width="45%" alt="Live demo: the model detects the Alif sign">
  <img src="docs/demo-ba.jpg" width="45%" alt="Live demo: the model detects the Ba sign">
</p>

This repository is the computer-vision research track of **[SignConnect](https://signconnect.digital)**, a project that helps deaf and hard-of-hearing people in Egypt and the Arab world communicate with the people around them.

It recognises the **32 letters of the Arabic Sign Language (ArSL) alphabet** from a normal webcam. We built it in four versions, each one fixing what the version before it could not do. Every version is kept here with its code, its README and its trained model, so students and researchers can see the full path and the mistakes along the way, not only the final model.

The final model (v4), a fine-tuned **ResNet-18**, reaches **90.02% accuracy** on **15 signers it never saw during training**.

> 📖 **Read the full story with charts:** [ArSL-CNN: Recognising the Arabic Sign Language Alphabet from a Webcam](https://wiki.signconnect.digital/?page=arsl-cnn-arabic-sign-language-recognition) on the SignConnect Wiki.

---

## Contents

- [Results](#results)
- [The four versions](#the-four-versions)
- [What we learned](#what-we-learned)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Trained models](#trained-models)
- [Datasets](#datasets)
- [v4 in detail](#v4-in-detail)
- [Reproducing the results](#reproducing-the-results)
- [Limitations](#limitations)
- [Ideas for future work](#ideas-for-future-work)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [Contact & support](#contact--support)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Results

| Version | Approach | Data | Classes | Evaluation | Accuracy |
|---|---|---|---|---|---|
| [v1](v1-landmarks-random-forest) | MediaPipe landmarks + Random Forest | 90 self-recorded sequences | 3 | 20% random split (18 sequences) | 100%\* |
| [v2](v2-landmarks-lstm) | MediaPipe landmarks + LSTM | ArASL2018 → 1,408 sequences | 32 | 20% split (282 sequences) | 4.6%\*\* |
| [v3](v3-cnn-keras) | CNN from scratch, 64×64 grayscale | ArASL2018, 54,049 images | 32 | 20% split (10,797 images) | 87.4%† |
| [v4](v4-resnet18-pytorch) | **ResNet-18 transfer learning, 416×416 colour** | **ArSL21L, 14,202 images** | **32** | **15 unseen signers (4,247 images)** | **90.02%** (macro F1 0.899) |

\* Only 3 signs and 18 test samples, so this number says little about real performance.

† Same model on the ArSL21L colour photos used by v4: **6.2%**.

\*\* Almost random (1/32 = 3.1%). MediaPipe found no hand in **98%** of the converted ArASL2018 images, so the model trained mostly on empty (all-zero) input. See [What we learned](#what-we-learned).

All numbers were measured again on 27 November 2026 with the released models and the scripts in this repository. The original v3 weights were not saved, so v3 was retrained with its unchanged `train_model.py`; that retrained model is the one in the release.

## The four versions

```mermaid
flowchart LR
    A["v1<br/>Landmarks + Random Forest<br/>self-recorded, 3 signs"] --> B["v2<br/>Landmarks + LSTM<br/>ArASL2018, 32 signs"]
    B --> C["v3<br/>CNN from scratch<br/>64×64 grayscale"]
    C --> D["v4<br/>ResNet-18 transfer learning<br/>416×416 colour, 90.02%"]
```

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Date | Oct 2025 | Oct 2025 | Oct 2025 | Oct 2025 |
| Input | 30 frames × 21 hand landmarks (x, y, z) | 30 frames × 21 hand landmarks | 64 × 64 grayscale image | 416 × 416 RGB image |
| Model | Random Forest (100 trees) | LSTM 64 → 128 → 64 → Dense | 3 × (Conv + MaxPool) → Dense | ResNet-18 (ImageNet), layer3 + layer4 + head fine-tuned |
| Framework | scikit-learn | TensorFlow / Keras | TensorFlow / Keras | PyTorch |
| Real-time input | MediaPipe hand tracking | MediaPipe hand tracking | fixed box or MediaPipe hand crop | centre 416 × 416 box |
| Folder | [`v1-landmarks-random-forest`](v1-landmarks-random-forest) | [`v2-landmarks-lstm`](v2-landmarks-lstm) | [`v3-cnn-keras`](v3-cnn-keras) | [`v4-resnet18-pytorch`](v4-resnet18-pytorch) |

Each folder has its own README, `requirements.txt` and scripts, and runs on its own.

## What we learned

These are the lessons we would give to anyone starting a sign-language recognition project.

1. **Recording your own data is slow.** v1 worked, but recording 30 sequences per letter by hand for 32 letters (and many people) does not scale. Start from a public dataset.
2. **Check that your feature extractor actually works on your data.** v2 ran MediaPipe Hands on the ArASL2018 images, which are small (64 × 64) grayscale close-ups of a hand. MediaPipe detected a hand in only about 2% of them, the rest became all-zero vectors, and the LSTM learned almost nothing (4.6%). The training script did not warn about this. `convert_dataset.py` now prints the share of images with no hand found.
3. **Don't model time when there is no time.** ArASL2018 is single still photos. Grouping 30 different photos into one "sequence" does not create motion, so an LSTM adds nothing for static letters.
4. **Lab images do not transfer well to webcams.** v3 learns ArASL2018 well, but those images are grayscale, low-resolution and taken against plain backgrounds. Real webcam frames have colour, clutter and different lighting. We measured it: v3 reaches 87.4% on ArASL2018's own validation split (98.9% on its training data), but only **6.2%** on the 4,247 ArSL21L colour photos used by v4, close to random.
5. **Transfer learning + realistic data wins.** v4 starts from ImageNet weights, uses colour images from 50 different people (ArSL21L), larger input, augmentation, a learning-rate scheduler and early stopping. It reaches 90.02% on signers it has never seen.
6. **Split by person, not by image.** v4's train and validation sets share no signers (35 vs 15). A random image split lets the model see the same hands in both sets and makes the accuracy look better than it is.

## Repository structure

```
ArSL-CNN/
├── README.md                     ← you are here
├── README.ar.md                  ← Arabic version
├── LICENSE                       ← MIT
├── CITATION.cff                  ← how to cite this work
├── notebooks/
│   └── ArSL_CNN_Demo.ipynb       ← Colab demo: samples, your photo, webcam, Grad-CAM
├── samples/                      ← 4 ArSL21L photos used by the notebook
├── docs/                         ← images used in the READMEs
│   ├── demo-alif.jpg, demo-ba.jpg
│   ├── arsl-32-classes.png
│   ├── v4-confusion-matrix.png
│   └── v4-gradcam.jpg
├── v1-landmarks-random-forest/
│   ├── collect_data.py           ← record landmark sequences from the webcam
│   ├── train_model.py            ← train the Random Forest
│   ├── realtime_recognition.py   ← live recognition
│   └── ArSL_Data/                ← recorded sequences (Alif, Ba, Ta)
├── v2-landmarks-lstm/
│   ├── convert_dataset.py        ← ArASL2018 images → landmark sequences
│   ├── train_model.py            ← train the LSTM
│   └── realtime_recognition.py
├── v3-cnn-keras/
│   ├── train_model.py            ← train the CNN on ArASL2018
│   ├── realtime_recognition.py   ← fixed box
│   └── realtime_recognition_handdetect.py  ← MediaPipe hand crop
└── v4-resnet18-pytorch/
    ├── model.py                  ← ResNet-18 + 32-class head
    ├── dataset.py                ← dataset loader + augmentation
    ├── train.py                  ← training with LR scheduler and early stopping
    ├── evaluate.py               ← accuracy, F1, per-class results, confusion matrix
    ├── infer.py                  ← live recognition (console)
    ├── infer-matplot.py          ← live recognition (camera window)
    └── data/                     ← class list and the train/val file lists
```

## Quick start

### In your browser (no install)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SignConnect-EG/ArSL-CNN/blob/main/notebooks/ArSL_CNN_Demo.ipynb)

The [Colab notebook](notebooks/ArSL_CNN_Demo.ipynb) downloads the model, runs it on sample photos, lets you try **your own photo or a webcam snapshot**, and shows **where the model looks** with Grad-CAM. Click the badge, then `Runtime → Run all`.

### On your computer

Try the best model (v4) with your webcam in a few minutes.

**1. Get the code**

```bash
git clone https://github.com/SignConnect-EG/ArSL-CNN.git
cd ArSL-CNN/v4-resnet18-pytorch
```

**2. Create an environment** (Python 3.10 recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch first using the command from [pytorch.org](https://pytorch.org/get-started/locally/). The CPU build is enough for live inference.

**3. Download the weights**

Download `best_arsl_cnn_model.pth` from the [latest release](../../releases/latest) and put it in `v4-resnet18-pytorch/`.

**4. Run**

```bash
python infer-matplot.py
```

Hold your hand sign inside the red box. The detected letter and its confidence appear above the image when the model is more than 90% sure. Close the window to stop.

To try another version, go into its folder and follow its README. Use a separate virtual environment per version, because v1–v3 use TensorFlow / MediaPipe and v4 uses PyTorch.

## Trained models

Model files are not stored in git. They are attached to the [GitHub Release](../../releases/latest).

| File | Version | Size | Put it in |
|---|---|---|---|
| `best_arsl_cnn_model.pth` | v4 ResNet-18 (PyTorch `state_dict`) | 45 MB | `v4-resnet18-pytorch/` |
| `arabic_sign_model.h5` + `class_labels.txt` | v3 CNN (Keras) | 8.3 MB | `v3-cnn-keras/` |
| `lstm_model.h5` + `signs_labels.pkl` | v2 LSTM (Keras) | 2.3 MB | `v2-landmarks-lstm/` |
| `ar_sign_language_model.pkl` | v1 Random Forest (scikit-learn) | 85 KB | `v1-landmarks-random-forest/` |

`.pkl` files are Python pickles. Only load pickles from sources you trust; the ones in our release were produced by the scripts in this repository.

## Datasets

The images are not stored in this repository. Both public datasets are free for research and education under **CC BY 4.0**; please cite their authors.

| Dataset | Used by | Images | Signers | Format | Link |
|---|---|---|---|---|---|
| **ArSL21L** — Arabic Sign Language Letter Dataset | v4 | 14,202 colour images, 32 letters | 50 | JPG + bounding boxes (YOLO `.txt`) | [Mendeley Data](https://data.mendeley.com/datasets/8hrn3bvdvk/1) |
| **ArASL2018** — Arabic Alphabets Sign Language Dataset | v2, v3 | 54,049 grayscale 64 × 64 images, 32 letters | 40+ | JPG, one folder per letter | [Mendeley Data](https://data.mendeley.com/datasets/y7pckrw6z2/1) |
| Self-recorded landmark sequences | v1 | 90 sequences × 30 frames, 3 letters | 1 | `.npy` (63 values per frame) | included in [`v1-landmarks-random-forest/ArSL_Data`](v1-landmarks-random-forest/ArSL_Data) |

**ArSL21L layout expected by v4** (file names carry signer id, age, gender and letter):

```
v4-resnet18-pytorch/data/sign_data/images/<signer>_<age>_<F|M>_<letter>_<n>.jpg
v4-resnet18-pytorch/data/sign_data/labels/<same name>.txt
```

The 32 classes, with the names used in code:

`ain, al, aleff, bb, dal, dha, dhad, fa, gaaf, ghain, ha, haa, jeem, kaaf, khaa, la, laam, meem, nun, ra, saad, seen, sheen, ta, taa, thaa, thal, toot, waw, ya, yaa, zay`

![The 32 Arabic Sign Language alphabet signs](docs/arsl-32-classes.png)

## v4 in detail

**Model.** ResNet-18 pre-trained on ImageNet. All layers are frozen except `layer3`, `layer4` and a new fully-connected layer with 32 outputs.

**Training.**

| Setting | Value |
|---|---|
| Input | 416 × 416 RGB, ImageNet mean/std normalisation |
| Augmentation | random rotation ±15°, horizontal flip, brightness/contrast jitter 0.1 |
| Optimiser | Adam, learning rate 1e-4 (only unfrozen layers) |
| Loss | cross-entropy |
| Scheduler | `ReduceLROnPlateau` on validation accuracy, factor 0.5, patience 3 |
| Early stopping | patience 5, up to 40 epochs |
| Batch size | 32 |
| Split | 9,955 train images (35 signers) / 4,247 validation images (15 other signers) |
| Hardware | single NVIDIA GPU (CUDA) |

**Results on the 15 unseen signers.** Accuracy **90.02%**, macro F1 **0.899**.

<details>
<summary>Per-class accuracy (click to open)</summary>

| Letter | Accuracy | Letter | Accuracy | Letter | Accuracy | Letter | Accuracy |
|---|---|---|---|---|---|---|---|
| waw | 99.2% | nun | 95.1% | ra | 91.9% | dhad | 85.4% |
| ain | 97.7% | khaa | 94.8% | kaaf | 91.9% | meem | 84.4% |
| ghain | 97.0% | thal | 94.8% | haa | 90.4% | taa | 84.4% |
| la | 97.0% | aleff | 94.8% | toot | 90.4% | dha | 83.7% |
| sheen | 97.0% | yaa | 94.1% | al | 89.6% | bb | 77.8% |
| ya | 97.0% | jeem | 93.3% | ta | 89.6% | fa | 77.8% |
| saad | 96.3% | thaa | 92.7% | zay | 87.4% | dal | 75.7% |
| ha | 95.6% | seen | 92.6% | laam | 85.6% | gaaf | 64.2% |

</details>

**Most common mistakes** (true → predicted): gaaf → fa (26), dha → taa (12), ta → thaa (12), dhad → saad (11), fa → saad (10). These pairs have very similar hand shapes, which makes them a good target for future work.

![v4 confusion matrix](docs/v4-confusion-matrix.png)

**Where the model looks.** [Grad-CAM](https://arxiv.org/abs/1610.02391) highlights the image regions that drove each prediction. On photos of people the model never saw, it focuses on the hand and fingers rather than the background, clothes or furniture. You can run this on your own photos in the [Colab notebook](notebooks/ArSL_CNN_Demo.ipynb).

![Grad-CAM: v4 focuses on the hand](docs/v4-gradcam.jpg)

**Live inference.** The centre 416 × 416 region of the webcam frame is cropped, normalised and classified. `infer-matplot.py` shows the camera with a red box and the prediction; `infer.py` prints predictions above 90% confidence to the console.

## Reproducing the results

**v4** (needs ArSL21L in `data/sign_data/` and the released weights):

```bash
cd v4-resnet18-pytorch
python evaluate.py     # accuracy, macro F1, per-class accuracy, confusion_matrix.png
python train.py        # continue fine-tuning from best_arsl_cnn_model.pth, or train from ImageNet weights if it is missing
```

**v3** (needs ArASL2018 in `ArASL_Database/`):

```bash
cd v3-cnn-keras
python train_model.py  # prints validation accuracy per epoch, saves arabic_sign_model.h5
```

**v2** (needs ArASL2018 in `ArASL_Database/`):

```bash
cd v2-landmarks-lstm
python convert_dataset.py   # also prints how many images had no detected hand
python train_model.py
```

**v1** (data included):

```bash
cd v1-landmarks-random-forest
python train_model.py
```

## Limitations

- **Static letters only.** The models recognise the 32 alphabet hand shapes, not words, sentences or signs that depend on movement.
- **One hand, fixed position (v4).** The hand must be inside the centre box; there is no hand detection or tracking in v4.
- **Similar letters.** gaaf, dal, fa and bb are below 80% accuracy.
- **Validation only.** v4 reports validation accuracy on unseen signers; there is no separate held-out test set, and the validation set was also used for early stopping and model selection.
- **Dataset bias.** ArSL21L has 50 signers; lighting, skin tone, background and camera quality in real use can differ.
- **Regional variation.** Sign languages differ between Arab countries. These models follow the alphabet used in the datasets.

## Ideas for future work

Good starting points for a student project or a paper:

- **Use the bounding boxes.** ArSL21L comes with hand bounding boxes. Train a detector (for example YOLO) to find the hand, then classify the crop, so the hand no longer has to stay in a fixed box.
- **Fix the confusing pairs.** Add targeted data or augmentation for gaaf/fa, dha/taa, ta/thaa and dhad/saad.
- **Stronger or lighter backbones.** Compare EfficientNet, ConvNeXt or MobileNetV3 (for phones) under the same signer-independent split.
- **Landmarks done right.** Revisit the v2 idea with real colour webcam images where MediaPipe works well, and compare landmark models with image models.
- **Words and sentences.** Move from letters to dynamic signs with video models (3D CNNs, transformers over landmark sequences).
- **Add a test set.** Keep a group of signers aside that is never used for training or model selection.
- **Export.** ONNX / TensorFlow Lite export for mobile and web.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Camera resolution ... is too low` (v4) | v4 needs a camera frame larger than 416 × 416. Most laptop webcams (640 × 480) work. |
| `Could not open webcam` | Close other apps using the camera, or change `cv2.VideoCapture(0)` to `1`. |
| `module 'mediapipe' has no attribute 'solutions'` | Newer MediaPipe releases removed the old API. Install the pinned version: `pip install mediapipe==0.10.14`. |
| MediaPipe will not install | Use Python 3.10 or 3.11. |
| Weights not found | Download the model from the release and put it in the same folder as the script, then run the script from that folder. |
| Training is very slow on Windows | Install the CUDA build of PyTorch. If data loading hangs, set `num_workers=0` in `train.py`. |
| Prediction stays on "Waiting for clear sign..." | Use good lighting and a plain background, and fill most of the red box with your hand. |

## Citation

If this code or the trained models help your work, please cite this repository (GitHub's **"Cite this repository"** button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{bedir_arsl_cnn_2025,
  author  = {Bedir, Amr},
  title   = {ArSL-CNN: Arabic Sign Language Alphabet Recognition},
  year    = {2025},
  url     = {https://github.com/SignConnect-EG/ArSL-CNN},
  note    = {SignConnect}
}
```

And the dataset you used:

```bibtex
@misc{arsl21l_2022,
  author    = {Gochoo, Munkhjargal},
  title     = {ArSL21L: Arabic Sign Language Letter Dataset},
  year      = {2022},
  publisher = {Mendeley Data},
  doi       = {10.17632/8hrn3bvdvk.1}
}

@article{latif_arasl_2019,
  author  = {Latif, Ghazanfar and Mohammad, Nazeeruddin and Alghazo, Jaafar and AlKhalaf, Roaa and AlKhalaf, Rawan},
  title   = {ArASL: Arabic Alphabets Sign Language Dataset},
  journal = {Data in Brief},
  volume  = {23},
  pages   = {103777},
  year    = {2019},
  doi     = {10.1016/j.dib.2019.103777}
}
```

The ArSL21L benchmark paper: G. Batnasan, M. Gochoo, M.-E. Otgonbold, F. Alnajjar and T. K. Shih, "ArSL21L: Arabic Sign Language Letter Dataset Benchmarking and an Educational Avatar for Metaverse Applications," *IEEE Global Engineering Education Conference (EDUCON)*, 2022, pp. 1814–1821.

## Contact & support

Need help running the code, using the models in your project or thesis, or want to collaborate? Write to us:

- **SignConnect team:** [info@signconnect.digital](mailto:info@signconnect.digital)
- **Amr Bedir:** [amrbedir@std.mans.edu.eg](mailto:amrbedir@std.mans.edu.eg)

You can also [open an issue](../../issues) for bugs and questions. Website: [signconnect.digital](https://signconnect.digital)

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets keep their own licenses (CC BY 4.0); see [Datasets](#datasets).

## Acknowledgements

- The authors of **ArSL21L** (United Arab Emirates University) and **ArASL2018** for making their datasets public.
- [MediaPipe](https://ai.google.dev/edge/mediapipe), [PyTorch](https://pytorch.org), [TensorFlow](https://www.tensorflow.org), [scikit-learn](https://scikit-learn.org) and [OpenCV](https://opencv.org).
- The deaf and hard-of-hearing community members and everyone who supports SignConnect.
