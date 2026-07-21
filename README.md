# CSC3109 Aerial Image Classification
**AY2025/2026 Trimester 3 — Group Project (Team 22)**

Fine-grained aerial scene recognition on Team 22's assigned NWPU-RESISC45 partition (4 visually confusable residential subcategories).

---

## Dataset

Four residential classes, 700 training + 100 held-out validation images each (2,800 train + 400 val = 3,200 total):

| Class | Description |
|---|---|
| `coastal_mansion` | Large-lot properties near water; pools + irregular lot geometry |
| `dense_residential` | Tightly packed urban housing, minimal open space |
| `mobile_home_park` | Grid-arranged rectangular mobile homes |
| `sparse_residential` | Low-density suburban housing with heavy vegetation |

---

## Repository Structure

```
CSC3109-Deep-Learning-Project/
├── data/
│   ├── train/
│   │   ├── coastal_mansion/            (700 images)
│   │   ├── dense_residential/          (700 images)
│   │   ├── mobile_home_park/           (700 images)
│   │   └── sparse_residential/         (700 images)
│   └── val/                            (100 held-out images per class)
├── notebooks/
│   ├── models.py                       # All 5 model architectures
│   ├── train_utils.py                  # Shared training pipeline
│   ├── 00_setup_eda.ipynb              # Setup + EDA
│   ├── 01_train_simplecnn.ipynb        # Train SimpleCNN+CBAM (Tushar)
│   ├── 02_train_resnet18.ipynb         # Train ResNet18 (Wang)
│   ├── 03_train_mobilenetv3.ipynb      # Train MobileNetV3-Small (Tan)
│   ├── 04_train_efficientnet.ipynb     # Train EfficientNet-B0 (Lim)
│   ├── 05_train_densenet121.ipynb      # Train DenseNet121 Multi-Scale (Ryson)
│   └── 06_evaluation.ipynb             # Combined eval + Grad-CAM
├── deploy/
│   ├── models.py                       # Re-exports from notebooks/models.py
│   ├── app.py                          # Streamlit inference UI
│   ├── api.py                          # FastAPI REST endpoint
│   ├── classes.json                    # 4 class names
│   └── Dockerfile
├── docker-compose.yml
├── project_specification/
├── results/
│   └── T22_report.md
└── requirements.txt
```

---

## Prerequisites

- **Python** 3.10 – 3.11
- **Git**
- **pip** (latest)
- **Optional:** NVIDIA GPU with CUDA 12.1+ for faster training

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone <repo-url> CSC3109-Deep-Learning-Project
cd CSC3109-Deep-Learning-Project
```

### 2. Verify the data layout
The `data/train/` and `data/val/` directories should already contain the four residential class subfolders (see structure above).

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

**If you have an NVIDIA GPU**, install PyTorch with CUDA for faster training:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Verify installation:**
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

---

## Running the Notebooks

Open the project in VS Code or Jupyter:
```bash
jupyter notebook notebooks/
```

Then run notebooks **in order**:

| # | Notebook | What it does | Est. time |
|---|---|---|---|
| 00 | `00_setup_eda.ipynb` | Environment check, class distribution, sample images, resolution analysis | ~1 min |
| 01 | `01_train_simplecnn.ipynb` | Train **SimpleCNN+CBAM** from scratch. Saves checkpoint to `notebooks/checkpoints/simple_cnn.pth` | ~5 min |
| 02 | `02_train_resnet18.ipynb` | Train **ResNet18** (transfer). Saves to `notebooks/checkpoints/resnet18.pth` | ~10 min |
| 03 | `03_train_mobilenetv3.ipynb` | Train **MobileNetV3-Small** (transfer). Saves to `notebooks/checkpoints/mobilenet_v3_small.pth` | ~8 min |
| 04 | `04_train_efficientnet.ipynb` | Train **EfficientNet-B0** (transfer). Saves to `notebooks/checkpoints/efficientnet_b0.pth` | ~10 min |
| 05 | `05_train_densenet121.ipynb` | Train **DenseNet121 Multi-Scale** (transfer). Saves to `notebooks/checkpoints/densenet121.pth` | ~15 min |
| 06 | `06_evaluation.ipynb` | Loads all 5 checkpoints, computes metrics, confusion matrices, Grad-CAM. **Run this last.** | ~2 min |

**Notes:**
- Notebooks 01–05 are **independent** — each teammate can run only their assigned model's notebook
- Notebook 06 **requires** all 5 `.pth` files in `notebooks/checkpoints/`
- All models default to `batch_size=32` — reduce to 16 if you run out of GPU memory

---

## Deployment

The deployed model is **MobileNetV3-Small** — the best held-out Macro F1 (0.9850) of all five models, with the smallest generalisation gap (0.0007), even though EfficientNet-B0 recorded the highest internal-validation accuracy (0.9929) at model-selection time.

### Local Streamlit (no Docker)
After training, copy your chosen checkpoint as the deployed model:
```bash
# Windows
copy notebooks\checkpoints\mobilenet_v3_small.pth deploy\best_model.pth

# macOS / Linux
cp notebooks/checkpoints/mobilenet_v3_small.pth deploy/best_model.pth
```

Then launch the app:
```bash
python -m streamlit run deploy/app.py
```
Open **http://localhost:8501** in your browser.

### Docker Deployment
```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI + Swagger | http://localhost:8000/docs |

The FastAPI endpoint accepts `POST /predict` with an image file and returns top-4 class probabilities + confidence scores.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `CUDA out of memory` | Open the notebook and change `BATCH_SIZE = 16` in the Configuration cell |
| `No module named 'notebooks'` | Make sure you run notebooks from the project root (`CSC3109-Deep-Learning-Project/`) |
| `FileNotFoundError: checkpoints/...` | You haven't run that model's training notebook yet |
| `deploy/best_model.pth not found` | Copy a trained checkpoint (see Deployment section) |
| `Streamlit: ModuleNotFoundError` | Run `pip install -r requirements.txt` again from project root |
| `Docker: best_model.pth` volume error | Copy the checkpoint first, or remove volume lines from `docker-compose.yml` |
| Training is slow (CPU only) | Expected. Each notebook takes 20–60 min on CPU. Reduce epochs or batch size. |

---

## Deep Learning Approaches

| # | Model | Type | Parameters | Key Innovation |
|---|---|---|---|---|
| 1 | SimpleCNN + CBAM | Custom scratch | 489K | CBAM attention + residual skip connections |
| 2 | ResNet18 | Transfer learning | 11.2M | Full backbone fine-tuned at lr×0.1 + fc at lr; no layers frozen |
| 3 | MobileNetV3-Small | Transfer learning | 1.52M | Full backbone fine-tuned at lr×0.1 + classifier at lr; SE attention |
| 4 | EfficientNet-B0 | Transfer learning | 4.01M | Full backbone fine-tuned at lr×0.1 + classifier at lr |
| 5 | DenseNet121 MultiScale | Transfer learning | 7.87M | 3-scale feature fusion (256+512+1024 ch); single LR, no backbone/head split |

Training: AdamW (LR 1e-3) + CosineAnnealingLR + early stopping (patience 5). No label smoothing is applied. Augmentation: H/V flip, ±180° rotation, mild ColorJitter.

---

## Team

| Member | Approach |
|---|---|
| Tushar Gupta | SimpleCNN + CBAM |
| Wang SunKang | ResNet18 |
| Tan Yale | MobileNetV3-Small |
| Lim Tze Kai | EfficientNet-B0 |
| Ryson Toh Wei Feng | DenseNet121 MultiScale |
"# project" 
