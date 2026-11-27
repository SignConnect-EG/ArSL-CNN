"""
Evaluate the trained ResNet-18 on the validation split.

Prints overall accuracy, macro F1, per-class accuracy and the most common
confusions, and saves a confusion-matrix image to confusion_matrix.png.

Usage (from this folder):
    python evaluate.py
"""
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import ArSLDataset, VAL_TRANSFORMS
from model import ResNet18Model

MODEL_WEIGHTS_PATH = 'best_arsl_cnn_model.pth'
YAML_CONFIG_PATH = 'data/sign.yaml'
VAL_LIST_PATH = 'data/val.txt'


def main():
    with open(YAML_CONFIG_PATH, 'r', encoding='utf-8') as f:
        class_names = yaml.safe_load(f)['names']
    n = len(class_names)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ResNet18Model(num_classes=n).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    val_dataset = ArSLDataset(data_file=VAL_LIST_PATH, yaml_file=YAML_CONFIG_PATH, transform=VAL_TRANSFORMS)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    preds, labels = [], []
    with torch.no_grad():
        for images, y in val_loader:
            preds.append(model(images.to(device)).argmax(1).cpu())
            labels.append(y)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()

    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    accuracy = (preds == labels).mean()
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)

    print(f"Device: {device}")
    print(f"Validation images: {len(labels)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {f1.mean():.4f}\n")

    print("Per-class accuracy (lowest first):")
    for i in np.argsort(recall):
        print(f"  {class_names[i]:<6} {recall[i] * 100:6.1f}%  ({cm[i].sum()} images)")

    confusions = [(cm[i, j], class_names[i], class_names[j]) for i in range(n) for j in range(n) if i != j and cm[i, j]]
    confusions.sort(reverse=True)
    print("\nMost common confusions (true -> predicted):")
    for count, t, p in confusions[:10]:
        print(f"  {t} -> {p}: {count}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nInstall matplotlib to save the confusion matrix image.")
        return

    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Validation confusion matrix (accuracy {accuracy * 100:.2f}%, n={len(labels)})")
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=110)
    print("\nSaved confusion_matrix.png")


if __name__ == '__main__':
    main()
