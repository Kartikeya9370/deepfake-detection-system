"""Run one image through a saved checkpoint from the training notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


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


def predict(image_path: Path, model_name: str, checkpoint_dir: Path) -> dict[str, object]:
    metadata_path = checkpoint_dir / "meta.json"
    checkpoint_path = checkpoint_dir / f"{model_name}.pt"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = metadata.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError("meta.json must contain a non-empty classes list")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, len(classes)).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    image_size = int(metadata.get("img_size", 224))
    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with Image.open(image_path) as source:
        tensor = preprocess(source.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return {
        "label": classes[index],
        "confidence": float(probabilities[index].item()),
        "model": model_name,
        "device": str(device),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify one image with a saved project checkpoint.")
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument("--model", choices=["SmallCNN", "ResNet18", "VGG16", "ViT"], default="ResNet18")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints"))
    args = parser.parse_args(argv)
    try:
        result = predict(args.image, args.model, args.checkpoint_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Inference failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
