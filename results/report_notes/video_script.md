# Video Script — CSC3109 Aerial Image Classification (3–5 min)

Target ~4 minutes. Narrate while demonstrating; zoom in so text is legible.

---

### [0:00 – 0:30] Introduction

 > "This is our CSC3109 group project, Team 22. We were assigned Set 22: four visually
 > confusable aerial residential categories — Coastal Mansion, Dense Residential, Mobile
 > Home Park, and Sparse Residential. Our goal was to build and compare **five** deep
 > learning classifiers and deploy the selected one in a Docker container."

**Show:** `README.md` overview + the 4 class names.

---

### [0:30 – 1:15] Dataset & EDA

> "Each class has 700 training images and 100 held-out validation images — 3,200 total,
> perfectly balanced. All images are 256×256 aerial RGB."

**Show (from `00_setup_eda.ipynb`):**
1. Sample image grid — "All four classes are residential scenes from above, so this is a
   fine-grained texture-and-density problem, not object recognition."
2. Class-distribution chart — "Perfectly balanced, so no class weighting is needed."
3. Channel histograms — "Mobile Home Park has the highest overall pixel intensity across all
   channels, likely from pale, closely-packed rooftop materials; Sparse Residential is
   darkest, reflecting heavier vegetation cover."

---

### [1:15 – 2:15] Training & Model Comparison

 > "We implemented five distinct approaches, each in its own notebook importing shared
 > utilities from `models.py` and `train_utils.py`."

**Show (one of the training notebooks, e.g. `04_train_efficientnet.ipynb`):**
1. SimpleCNN + CBAM — "Approach 1: a custom CNN trained from scratch as our baseline."
2. ResNet18, MobileNetV3-Small, EfficientNet-B0, DenseNet121 (multi-scale) —
   "Approaches 2–5: ImageNet-pretrained backbones. Three of them (ResNet18, MobileNetV3-Small,
   EfficientNet-B0) fine-tune the entire backbone at a 10x-reduced learning rate alongside the
   classifier head — no layers are frozen. DenseNet121 trains at a single learning rate
   across the whole network."
3. Internal-validation accuracy ranking — "We select the model by **internal-validation
   accuracy** (the actual criterion the training loop checkpoints on), because the held-out
   set must not influence training decisions. **MobileNetV3-Small is our deployed model** —
   in this training run EfficientNet-B0 actually posts the highest internal-validation
   accuracy (0.9929), but as we'll see, that's not the whole story."

---

### [2:15 – 3:00] Final Evaluation

 > "We then evaluate all five models once on the held-out set."

**Show (`06_evaluation.ipynb` — comparison table, confusion matrices):**
1. Deployed model (MobileNetV3-Small): **Accuracy 98.50%, Macro F1 0.9850.**
2. Confusion matrix — "For MobileNetV3-Small, every error falls along the Dense ↔ Sparse
   Residential axis, split evenly in both directions; Mobile Home Park and Coastal Mansion
   are perfectly classified."
3. Generalisation-gap chart — "The key insight: **MobileNetV3-Small is the best generaliser**
   (smallest gap of all five, 0.0007) and also the best held-out Macro F1 — even though
   EfficientNet-B0 scored higher on internal validation. SimpleCNN, our from-scratch model,
   shows by far the largest gap — Dense Residential recall drops to 0.66 on held-out data,
   while the four transfer-learning models all stay above 0.87."

---

### [3:00 – 4:00] Deployment Demo

> "The selected model is deployed as a Streamlit app and a FastAPI endpoint, both containerised."

**Option A (no Docker):**
```bash
python -m streamlit run deploy/app.py
```
Open `http://localhost:8501`, drag in a sample image from `data/val/`. Show the prediction,
the **Grad-CAM heatmap** (what the model looked at), and toggle **Test-Time Augmentation**.

**Option B (Docker):**
```bash
docker compose up --build
```
Streamlit on `:8501`, FastAPI on `:8000`. Open `http://localhost:8000/docs` and `POST /predict`
an image to show the JSON response with confidence scores.

---

### [4:00 – 4:30] Key Findings & Wrap-up

> "Our key findings:
> - **The best internal-validation model and the best generaliser were not the same model
>   this time.** EfficientNet-B0 topped internal-validation accuracy, but MobileNetV3-Small —
>   our deployed model — posted the best held-out Macro F1 and the smallest generalisation
>   gap. That's exactly why held-out evaluation, not just the internal selection criterion,
>   has to be the final check.
> - **ImageNet pretraining, not backbone size, drove the gap.** All four pretrained
>   backbones — ResNet18 (11.2M params), MobileNetV3-Small (1.52M), EfficientNet-B0 (4.01M),
>   and DenseNet121 (7.9M) — generalised well regardless of size. Only SimpleCNN, trained
>   from scratch with no ImageNet prior, showed a large generalisation gap.
> - **Augmentation must be earned, not borrowed.** We corrected rotation from ±20° to ±180°
>   once we reasoned about arbitrary satellite pass angles.
> - **Visual confusion is real.** Mobile Home Park is near-perfect; Dense vs. Sparse
>   Residential is genuinely subjective at transitional densities."

> "Thank you."

---

## Tips
- Record in one continuous take if possible.
- Zoom in on terminal and browser windows.
- Stay under the 5-minute limit (aim for ~4).
