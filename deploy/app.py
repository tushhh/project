from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

from deploy.models import create_model, get_inference_transform

MODEL_PATH = Path(os.getenv("MODEL_PATH", "deploy/best_model.pth"))
CLASSES_PATH = Path(os.getenv("CLASSES_PATH", "deploy/classes.json"))
DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "efficientnet_b0")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
ENSEMBLE_DIR = Path(os.getenv("ENSEMBLE_DIR", "deploy/models"))

_cached_model = None
_cached_classes = None
_cached_model_name = None
_cached_ensemble: list | None = None


def _load_classes():
    return json.loads(Path(CLASSES_PATH).read_text(encoding="utf-8"))


def _ensure_model():
    global _cached_model, _cached_classes, _cached_model_name
    if _cached_model is not None:
        return _cached_model, _cached_classes, _cached_model_name
    checkpoint = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
    _cached_classes = _load_classes()
    model_name = checkpoint.get("model_name", DEFAULT_MODEL_NAME)
    _cached_model = create_model(model_name, len(_cached_classes), pretrained=False)
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
    _cached_model.load_state_dict(state_dict)
    _cached_model.eval()
    _cached_model_name = model_name
    return _cached_model, _cached_classes, _cached_model_name


def _load_ensemble_models() -> list:
    global _cached_ensemble
    if _cached_ensemble is not None:
        return _cached_ensemble
    if not ENSEMBLE_DIR.exists():
        _cached_ensemble = []
        return _cached_ensemble
    paths = sorted(list(ENSEMBLE_DIR.glob("*.pth")) + list(ENSEMBLE_DIR.glob("*.pt")))
    if len(paths) < 2:
        _cached_ensemble = []
        return _cached_ensemble
    classes = _load_classes()
    ensemble = []
    for p in paths:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        name = ckpt.get("model_name", DEFAULT_MODEL_NAME)
        m = create_model(name, len(classes), pretrained=False)
        sd = ckpt.get("model_state_dict") or ckpt.get("state_dict")
        m.load_state_dict(sd)
        m.eval()
        ensemble.append((name, m))
    _cached_ensemble = ensemble
    return ensemble


def _get_tta_transforms(image_size: int) -> list[transforms.Compose]:
    base = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    augmentations = [
        [],
        [transforms.RandomHorizontalFlip(p=1.0)],
        [transforms.RandomVerticalFlip(p=1.0)],
        [transforms.RandomHorizontalFlip(p=1.0),
         transforms.RandomVerticalFlip(p=1.0)],
        [transforms.RandomRotation((90, 90))],
        [transforms.RandomRotation((180, 180))],
        [transforms.RandomRotation((270, 270))],
        [transforms.RandomRotation((45, 45))],
    ]
    return [
        transforms.Compose([transforms.Resize((image_size, image_size))] + aug + base[1:])
        for aug in augmentations
    ]


def _run_model(model, image: Image.Image, image_size: int, use_tta: bool) -> torch.Tensor:
    if use_tta:
        tta_transforms = _get_tta_transforms(image_size)
        all_probs = []
        for t in tta_transforms:
            tensor = t(image.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                all_probs.append(torch.softmax(model(tensor), dim=1).squeeze(0))
        return torch.stack(all_probs).mean(dim=0)
    tensor = get_inference_transform(image_size)(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(model(tensor), dim=1).squeeze(0)


def predict(image: Image.Image, use_tta: bool = True):
    model, classes, _ = _ensure_model()
    probabilities = _run_model(model, image, IMAGE_SIZE, use_tta)
    top_k = min(4, len(classes))
    values, indices = torch.topk(probabilities, k=top_k)
    return [(classes[idx.item()], float(value.item())) for value, idx in zip(values, indices)]


def predict_ensemble(image: Image.Image, use_tta: bool = True):
    ensemble = _load_ensemble_models()
    _, classes, _ = _ensure_model()
    all_probs = [_run_model(m, image, IMAGE_SIZE, use_tta) for _, m in ensemble]
    avg = torch.stack(all_probs).mean(dim=0)
    top_k = min(4, len(classes))
    values, indices = torch.topk(avg, k=top_k)
    return [(classes[idx.item()], float(v.item())) for v, idx in zip(values, indices)]


def _get_target_layer(model, model_name: str):
    name = model_name.lower()
    if name == "simple_cnn":
        return model.block4.main[0]
    if name == "resnet18":
        return model.layer4[-1].conv2
    if name in {"mobilenet_v3_small", "efficientnet_b0"}:
        return model.features[-1]
    if name == "densenet121":
        if hasattr(model, "stage3"):
            return model.stage3[0]
        return model.features.denseblock4
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            last_conv = m
    return last_conv


def generate_gradcam(image: Image.Image) -> np.ndarray | None:
    model, classes, model_name = _ensure_model()
    target_layer = _get_target_layer(model, model_name)
    if target_layer is None:
        return None
    transform = get_inference_transform(IMAGE_SIZE)
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    pred_class = logits.argmax(dim=1).item()
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(pred_class)])[0]
    rgb_image = np.array(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    return show_cam_on_image(rgb_image.astype(np.float32), grayscale_cam, use_rgb=True)


def main():
    st.set_page_config(
        page_title="Aerial Scene Classifier",
        page_icon="satellite",
        layout="wide",
    )

    st.title("Aerial Scene Classifier")
    st.caption("Upload an aerial image to classify it into one of four residential subcategories: coastal_mansion, dense_residential, mobile_home_park, sparse_residential.")

    if not MODEL_PATH.exists():
        st.error(f"Model not found at {MODEL_PATH}. Run training notebooks first.")
        return

    _, classes, model_name = _ensure_model()
    ensemble_models = _load_ensemble_models()

    with st.sidebar:
        st.header("Settings")
        use_tta = st.toggle(
            "Test-Time Augmentation (TTA)",
            value=True,
            help="Shows the image in 8 orientations and averages results. More reliable, slightly slower.",
        )
        show_gradcam = st.toggle(
            "Show Grad-CAM Heatmap",
            value=True,
            help="Highlights which pixels the model focused on to make its decision.",
        )
        st.divider()
        if len(ensemble_models) >= 2:
            use_ensemble = st.toggle(
                f"Ensemble Mode ({len(ensemble_models)} models)",
                value=False,
                help=f"Averages predictions from {len(ensemble_models)} models in deploy/models/.",
            )
        else:
            use_ensemble = False
            st.caption("**Ensemble:** place 2+ checkpoints in `deploy/models/` to enable.")
        st.divider()
        st.caption(f"Model: `{model_name}`")
        st.caption(f"Classes ({len(classes)}): {', '.join(classes)}")

    uploaded_file = st.file_uploader(
        "Choose an aerial image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is None:
        st.info("Upload a satellite image above to get started.")
        return

    image = Image.open(uploaded_file)

    if use_ensemble:
        predictions = predict_ensemble(image, use_tta=use_tta)
    else:
        predictions = predict(image, use_tta=use_tta)

    best_label, best_confidence = predictions[0]

    if show_gradcam:
        col1, col2, col3 = st.columns([1, 1, 1])
    else:
        col1, col3 = st.columns([1, 1])

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    if show_gradcam:
        with col2:
            st.subheader("Grad-CAM: What the model saw")
            heatmap = generate_gradcam(image)
            if heatmap is not None:
                st.image(heatmap, use_container_width=True)
                st.caption("Red = high attention. The model focused on these areas to decide.")
            else:
                st.warning("Grad-CAM not available for this model architecture.")

    with col3:
        st.subheader("Prediction")
        if use_ensemble:
            st.caption(f"Ensemble of {len(ensemble_models)} models")
        st.metric(
            label="Predicted Class",
            value=best_label.replace("_", " ").title(),
        )
        st.metric(
            label="Confidence",
            value=f"{best_confidence * 100:.1f}%",
        )
        if use_tta:
            st.caption("TTA active: averaged over 8 orientations.")

        st.divider()
        st.subheader("All Class Scores")
        chart_data = pd.DataFrame(predictions, columns=["Class", "Confidence"])
        chart_data["Class"] = chart_data["Class"].str.replace("_", " ").str.title()
        chart_data = chart_data.set_index("Class")
        st.bar_chart(chart_data)


if __name__ == "__main__":
    main()
