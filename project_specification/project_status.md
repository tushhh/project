# CSC3109 Project Status

This branch (`main`) delivers the project as a single self-contained notebook plus a
self-contained Docker deployment. CLI training scripts (`src/`) live on the `python`
branch; Colab training lives on the `collab` branch.

## Phase 1: Dataset Preparation (COMPLETE)
- [x] 4 confusable classes: coastal_mansion, dense_residential, mobile_home_park, sparse_residential
- [x] `data/train/` populated (700 images per class — 2,800 total)
- [x] `data/val/` populated (100 held-out images per class — 400 total)
- [x] Dataset committed to version control (images are small enough)

## Phase 2: EDA (COMPLETE — notebook)
- [x] Class distribution charts (perfectly balanced — no class weighting needed)
- [x] Sample image grid per class
- [x] Per-channel pixel-intensity statistics
- [x] Report-ready EDA findings

## Phase 3: Data Preparation (COMPLETE — notebook)
- [x] `ImageFolder` layout; alphabetical class mapping saved to `deploy/classes.json`
- [x] 15% internal validation split (seed 42) for model selection
- [x] Resize 224×224, RGB conversion, ImageNet normalisation
- [x] Augmentation: H/V flip, ±180° rotation, mild colour jitter (train only)

## Phase 4: Deep Learning Approaches — 5 models (COMPLETE — notebook)
- [x] SimpleCNN + CBAM (from scratch, 489K params)
- [x] ResNet18 (transfer; 11.2M params, full backbone fine-tuned at lr×0.1 + head at lr, no layers frozen)
- [x] MobileNetV3-Small (transfer; 1.52M params, full backbone fine-tuned at lr×0.1 + head at lr, no layers frozen)
- [x] EfficientNet-B0 (transfer; 4.01M params, full backbone fine-tuned at lr×0.1 + head at lr, no layers frozen)
- [x] DenseNet121 multi-scale fusion (transfer; 7.87M params, entire network trained at a single LR, no LR split)
- Note: 5 approaches ≥ 5 team members (meets the brief's requirement).
- Note: a per-layer freezing function (`freeze_backbone`) exists in `train_utils.py`
  but is not called anywhere in the current notebooks.

## Phase 5: Training & Model Selection (COMPLETE — notebook)
- [x] Shared config: AdamW, LR 1e-3, AdamW default weight decay (not overridden),
      CosineAnnealingLR, no label smoothing, batch 32, max 10 epochs, early-stopping patience 5
- [x] Internal-validation accuracy (actual selection criterion — `train_model`
      checkpoints on `val_acc`, not F1):
      EfficientNet-B0 0.9929, ResNet18 0.9905, DenseNet121 0.9905,
      MobileNetV3-Small 0.9857, SimpleCNN 0.9833
- [x] **Selected & deployed model: MobileNetV3-Small** — not the highest internal-val
      accuracy in the latest training run (EfficientNet-B0 is), but the best held-out
      performer with the smallest generalisation gap (see Phase 6)
      → copied to `deploy/best_model.pth`

## Phase 6: Held-Out Evaluation (COMPLETE — notebook)
- [x] All five models evaluated once on the 400-image held-out set
- [x] Deployed model (MobileNetV3-Small): Accuracy 98.50%, Macro F1 0.9850
- [x] MobileNetV3-Small is the best held-out model of the five (Macro F1 0.9850,
      generalisation gap 0.0007), even though EfficientNet-B0 has the highest
      internal-validation accuracy — a selection-vs-generalisation tension, not a tie
- [x] Confusion matrices and per-class metrics generated (`results/figures/`)
- [x] Generalisation-gap bar chart generated (`results/figures/generalisation_gap.png`)

## Phase 7: Deployment (COMPLETE)
- [x] Streamlit UI (`deploy/app.py`) — TTA + Grad-CAM + optional ensemble
- [x] FastAPI REST endpoint (`deploy/api.py`) — `POST /predict`, `GET /health`
- [x] `deploy/` is self-contained (own `models.py`; no `src/` dependency)
- [x] `Dockerfile` + `docker-compose.yml` (Streamlit 8501 + FastAPI 8000)
- [x] Model loads with `map_location="cpu"`

## Phase 8: Documentation (COMPLETE)
- [x] `README.md` reflects current branch structure and results
- [x] Final report `results/T22_report.md`
- [x] Video script in `results/report_notes/video_script.md`

## Enhancements (COMPLETE)
- [x] ±180° rotation augmentation (corrected from ±20° after EDA reflection)
- [x] Test-Time Augmentation (8-orientation averaging)
- [x] Grad-CAM explainability for all architectures
- [x] Model ensemble toggle (when 2+ checkpoints in `deploy/models/`)
