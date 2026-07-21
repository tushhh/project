"""Model definitions for deployment — re-exports from notebooks/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notebooks.models import (  # noqa: E402, F401
    ChannelAttention,
    SpatialAttention,
    CBAM,
    ResBlock,
    SimpleCNN,
    DenseNet121MultiScale,
    create_model,
)

from torchvision import transforms  # noqa: E402


def get_inference_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
