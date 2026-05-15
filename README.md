# VAN (Visual Attention Network) for Multi-Label Chest X-Ray Classification

This repository contains a **PyTorch implementation of VAN** (hierarchical backbone with **Large Kernel Attention**) for **multi-label** chest X-ray classification on the **NIH Chest X-ray sample** (via [KaggleHub](https://github.com/Kaggle/kagglehub)).

---

## Project overview

Each image can show several findings at once. The notebook builds **15 binary labels** from `Finding Labels` in the NIH sample metadata, trains a **VAN-B0–style** encoder (patch embedding stages, LKA blocks, global pooling, linear head), and evaluates with **AUROC**, **accuracy**, **precision**, **recall**, and **mAP** at threshold **0.5**. **Class imbalance** is handled with **per-class `pos_weight`** in `BCEWithLogitsLoss`.

For theory, ablations, and write-up, see **`Project_REPORT_VAN.pdf`**. The runnable pipeline and figures live in **`VAN_CheXray.ipynb`**.

---

## Technologies

- Python 3.8+
- PyTorch, torchvision
- `timm` (DropPath and weight init helpers)
- scikit-learn, matplotlib, seaborn
- Optional: `pytorch-grad-cam` (attention / CAM visualization cells)
- `kagglehub` (downloads the NIH sample used in the notebook)

---

## Repository layout

```text
.
├── metrics_VAN_chestxray/
│   └── metrics/
│       └── final/
│           └── metrics.json      # Test metrics from the notebook run (see summary inside)
├── model_weights/
│   └── van_chest_xray_model.pth  # Trained VAN state_dict (matches notebook architecture)
├── VAN_CheXray.ipynb             # Data prep, training, evaluation, optional Grad-CAM
├── Project_REPORT_VAN.pdf        # Formal project report
├── test_df_full.csv              # Optional / auxiliary CSV (not required for NIH sample path)
├── train_df_full.csv
└── README.md
```

---

## Weights

**`model_weights/van_chest_xray_model.pth`** is the saved **`state_dict`** for `VAN(num_classes=15)` as defined in the notebook. After cloning, load with:

```python
model = VAN(num_classes=15).to(device)
model.load_state_dict(torch.load("model_weights/van_chest_xray_model.pth", map_location=device))
model.eval()
```

Paths in **`VAN_CheXray.ipynb`** are set to read/write this file under **`model_weights/`**. On Google Colab, you can still use `files.upload()` / `files.download()` if you adjust paths to match your runtime.

---

## Metrics

**`metrics_VAN_chestxray/metrics/final/metrics.json`** holds **per-class** results and **mean test AUROC (~0.708)** from the executed evaluation cells in **`VAN_CheXray.ipynb`** (aligned with **`Project_REPORT_VAN.pdf`**). Re-run the evaluation section of the notebook to regenerate metrics if you change the split or data.

---

## Quick start

1. Create a virtual environment and install PyTorch, then `pip install pandas pillow scikit-learn matplotlib seaborn timm kagglehub` (and `pytorch-grad-cam` if you run the CAM cells).
2. Open **`VAN_CheXray.ipynb`**, run from the top. The first cells download the NIH sample through KaggleHub and build train/val/test loaders.
3. For inference only, instantiate **`VAN`**, load **`model_weights/van_chest_xray_model.pth`**, and run the evaluation cells.

---

## Note on the dataset path

The notebook sets `IMG_DIR = os.path.join(path, "sample/images")` where `path` comes from `kagglehub.dataset_download("nih-chest-xrays/sample")`. If you use your own copy of the data, point **`path`** / **`IMG_DIR`** to that root instead.
