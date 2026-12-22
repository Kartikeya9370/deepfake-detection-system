"""CPU-only tests for the single-image inference CLI.

The checkpoints here hold random weights, so these tests check wiring, input
validation, and notebook/CLI compatibility. They say nothing about detection
accuracy.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import timm
import torch
from PIL import Image
from torchvision import models

import inference

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Deepfake_Detection.ipynb"
CLASSES = ["Fake", "Real"]
IMAGE_SIZE = 64


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "sample.png"
    # Non-square on purpose: the CLI must resize to the square size in meta.json.
    Image.new("RGB", (80, 48), color=(120, 30, 200)).save(path)
    return path


@pytest.fixture
def checkpoint_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    torch.manual_seed(0)
    torch.save(inference.SmallCNN(len(CLASSES)).state_dict(), directory / "SmallCNN.pt")
    write_meta(directory, {"classes": CLASSES, "POS_CLASS_IDX": 0, "img_size": IMAGE_SIZE})
    return directory


def write_meta(directory: Path, meta: object) -> None:
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def run_cli(*args: str) -> int:
    return inference.main([*args, "--device", "cpu"])


@pytest.mark.parametrize("name", inference.MODEL_NAMES)
def test_build_model_returns_one_logit_per_class(name: str) -> None:
    model = inference.build_model(name, num_classes=2).eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 2)


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        inference.build_model("ResNet50", num_classes=2)


def test_preprocess_resizes_and_normalizes() -> None:
    tensor = inference.build_preprocess(IMAGE_SIZE)(Image.new("RGB", (80, 48), color=(255, 255, 255)))
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    # A white pixel maps to (1 - mean) / std in each channel.
    expected = (1 - torch.tensor(inference.IMAGENET_MEAN)) / torch.tensor(inference.IMAGENET_STD)
    assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-5)


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_predict_returns_a_known_label(checkpoint_dir: Path, tmp_path: Path, mode: str) -> None:
    image = tmp_path / f"sample_{mode}.png"
    Image.new(mode, (80, 48)).save(image)
    result = inference.predict(image, "SmallCNN", checkpoint_dir, device="cpu")
    assert result["label"] in CLASSES
    assert 0.5 <= result["confidence"] <= 1.0  # argmax of a two-class softmax
    assert result["model"] == "SmallCNN"
    assert result["device"] == "cpu"


def test_cli_prints_json(checkpoint_dir: Path, image_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = run_cli(str(image_path), "--model", "SmallCNN", "--checkpoint-dir", str(checkpoint_dir))
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"label", "confidence", "model", "device"}
    assert result["label"] in CLASSES


def test_cli_rejects_unknown_model(checkpoint_dir: Path, image_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(str(image_path), "--model", "ResNet50", "--checkpoint-dir", str(checkpoint_dir))
    assert exit_info.value.code == 2


def _missing_image(directory: Path, image: Path) -> Path:
    return image.with_name("does_not_exist.png")


def _missing_meta(directory: Path, image: Path) -> Path:
    (directory / "meta.json").unlink()
    return image


def _missing_checkpoint(directory: Path, image: Path) -> Path:
    (directory / "SmallCNN.pt").unlink()
    return image


def _empty_classes(directory: Path, image: Path) -> Path:
    write_meta(directory, {"classes": [], "img_size": IMAGE_SIZE})
    return image


def _meta_not_an_object(directory: Path, image: Path) -> Path:
    write_meta(directory, CLASSES)
    return image


def _bad_image_size(directory: Path, image: Path) -> Path:
    write_meta(directory, {"classes": CLASSES, "img_size": None})
    return image


def _class_count_mismatch(directory: Path, image: Path) -> Path:
    write_meta(directory, {"classes": ["Fake", "Real", "Unknown"], "img_size": IMAGE_SIZE})
    return image


def _not_an_image(directory: Path, image: Path) -> Path:
    image.write_text("not an image", encoding="utf-8")
    return image


@pytest.mark.parametrize(
    ("break_input", "message"),
    [
        (_missing_image, "Image not found"),
        (_missing_meta, "Checkpoint metadata not found"),
        (_missing_checkpoint, "Model checkpoint not found"),
        (_empty_classes, "non-empty classes list"),
        (_meta_not_an_object, "JSON object"),
        (_bad_image_size, "img_size"),
        (_class_count_mismatch, "size mismatch"),
        (_not_an_image, "cannot identify image file"),
    ],
)
def test_cli_reports_bad_inputs_without_a_traceback(
    checkpoint_dir: Path,
    image_path: Path,
    capsys: pytest.CaptureFixture[str],
    break_input,
    message: str,
) -> None:
    image = break_input(checkpoint_dir, image_path)
    with pytest.raises(SystemExit) as exit_info:
        run_cli(str(image), "--model", "SmallCNN", "--checkpoint-dir", str(checkpoint_dir))
    assert exit_info.value.code == 1
    stderr = capsys.readouterr().err
    assert stderr.startswith("Inference failed:")
    assert message in stderr


def test_cuda_request_fails_cleanly_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA was requested"):
        inference.resolve_device("cuda")
    assert inference.resolve_device("auto") == torch.device("cpu")


def notebook_definitions() -> dict[str, object]:
    """Execute only the model class and builder definitions from the notebook."""
    wanted = {"SmallCNN", "build_resnet18", "build_vgg16", "build_vit"}
    namespace: dict[str, object] = {"nn": torch.nn, "models": models, "timm": timm}
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes = [node for node in tree.body if getattr(node, "name", None) in wanted]
        if nodes:
            module = ast.Module(body=nodes, type_ignores=[])
            exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    missing = wanted - namespace.keys()
    assert not missing, f"Notebook no longer defines: {sorted(missing)}"
    return namespace


@pytest.mark.parametrize(
    ("name", "make_notebook_model"),
    [
        ("SmallCNN", lambda ns: ns["SmallCNN"](num_classes=2)),
        ("ResNet18", lambda ns: ns["build_resnet18"](2, pretrained=False)),
        ("VGG16", lambda ns: ns["build_vgg16"](2, pretrained=False)),
        ("ViT", lambda ns: ns["build_vit"](2, pretrained=False)),
    ],
)
def test_cli_models_load_notebook_checkpoints(name: str, make_notebook_model) -> None:
    """A state_dict saved by the notebook must load into the CLI's architecture."""
    notebook_model = make_notebook_model(notebook_definitions())
    cli_model = inference.build_model(name, num_classes=2)
    cli_model.load_state_dict(notebook_model.state_dict(), strict=True)
