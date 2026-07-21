"""FastAPI REST endpoint for aerial scene classification."""
from __future__ import annotations

import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from deploy.app import _ensure_model, predict

app = FastAPI(
    title="Aerial Scene Classifier API",
    description=(
        "REST inference endpoint for the CSC3109 aerial scene classifier. "
        "POST an image to /predict and receive class probabilities."
    ),
    version="1.0.0",
)


@app.get("/health")
def health():
    """Liveness check - also confirms the model is loaded."""
    _, classes, model_name = _ensure_model()
    return {"status": "ok", "model": model_name, "classes": classes}


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(..., description="Aerial image (JPG / PNG / BMP / WebP)"),
    use_tta: bool = True,
):
    """
    Classify an aerial image.

    Returns top-4 class predictions with confidence scores (0-1).
    Set `use_tta=false` to skip Test-Time Augmentation for faster (but slightly less stable) results.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    results = predict(image, use_tta=use_tta)
    return {
        "predictions": [
            {"class": cls, "confidence": round(conf, 4)}
            for cls, conf in results
        ],
        "tta_used": use_tta,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
