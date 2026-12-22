"""Run one image through a saved checkpoint from the training notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

MODEL_NAMES = ("SmallCNN", "ResNet18", "VGG16", "ViT")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, num_classes))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(image)).flatten(1))


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "SmallCNN":
        return SmallCNN(num_classes)
    if name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "VGG16":
        model = models.vgg16(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if name == "ViT":
        import timm

        return timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=num_classes)
    raise ValueError(f"Unsupported model: {name}")


def build_preprocess(image_size: int) -> transforms.Compose:
    """Match the notebook's deterministic evaluation transform."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_metadata(metadata_path: Path) -> tuple[list[str], int]:
    """Read the class names and image size that the notebook writes to meta.json."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("meta.json must contain a JSON object")
    classes = metadata.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(name, str) for name in classes):
        raise ValueError("meta.json must contain a non-empty classes list")
    image_size = metadata.get("img_size", 224)
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("meta.json img_size must be a positive integer")
    return classes, image_size


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


def predict(
    image_path: Path, model_name: str, checkpoint_dir: Path, device: str = "auto"
) -> dict[str, object]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model: {model_name}")
    metadata_path = checkpoint_dir / "meta.json"
    checkpoint_path = checkpoint_dir / f"{model_name}.pt"
    # Check every input before building a model: VGG16 alone has ~134M parameters.
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    classes, image_size = load_metadata(metadata_path)
    target = resolve_device(device)
    model = build_model(model_name, len(classes)).to(target)
    state = torch.load(checkpoint_path, map_location=target, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    preprocess = build_preprocess(image_size)
    with Image.open(image_path) as source:
        tensor = preprocess(source.convert("RGB")).unsqueeze(0).to(target)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return {
        "label": classes[index],
        "confidence": float(probabilities[index].item()),
        "model": model_name,
        "device": str(target),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify one image with a saved project checkpoint.")
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument("--model", choices=MODEL_NAMES, default="ResNet18")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto",
        help="Compute device; auto uses CUDA when available",
    )
    args = parser.parse_args(argv)
    try:
        result = predict(args.image, args.model, args.checkpoint_dir, args.device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Inference failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
