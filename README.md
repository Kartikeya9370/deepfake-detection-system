# DeepFake Detection System

A notebook workflow for binary real/fake image classification, comparing a SmallCNN baseline with pretrained ResNet18, VGG16, and Vision Transformer models.

## Canonical notebook

Open [Deepfake_Detection.ipynb](./Deepfake_Detection.ipynb) in Jupyter Notebook, JupyterLab, or Google Colab. Run the cells from top to bottom.

## Setup

Use Python 3.11 or newer.

1. Install a PyTorch and TorchVision pair matching your operating system and compute platform from the [official PyTorch selector](https://pytorch.org/get-started/locally/).
2. Install the project dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Open the notebook and run its setup and dataset cells before training.

The notebook downloads the [DeepFake vs Real 60K dataset](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k) with KaggleHub. If Kaggle requests account access or acceptance of dataset terms, complete that through Kaggle's supported flow; do not store credentials in the notebook or repository. A GPU is recommended because training four models may take hours on a CPU.

## Training and evaluation

The notebook documents the random seed, dataset split, model settings, and epoch batch cap in its configuration cell. Set `max_batches_per_epoch` to `None` to use all batches. Model comparison is reported on the validation split. The notebook notes the project's dataset-integrity concern and does not present validation metrics as an independent test benchmark.

See [MODEL_COMPARISON.md](./MODEL_COMPARISON.md) for the recorded historical validation metrics, their limitations, and dataset provenance. Those metrics come from saved output in the original notebook; they have not been freshly reproduced with the canonical notebook in this PR.

Read the [model card](./MODEL_CARD.md) for intended use, dataset and evaluation limits, privacy and bias risks, and the explicit non-deployment boundary.

Model checkpoints and inference metadata are written under `artifacts/checkpoints/`. After the validation cell runs, the notebook also writes `artifacts/validation_metrics.csv` and `artifacts/experiment_metadata.json`; the metadata records the UTC run time, dataset and classes, fixed seed, split fractions and sample counts, full training configuration, validation metrics, and artifact paths. The `artifacts/` directory is ignored by Git.

## Single-image inference

After running the notebook's checkpoint and metadata export cell, classify one image with:

```bash
python inference.py path/to/image.jpg --model ResNet18
```

Choose `SmallCNN`, `ResNet18`, `VGG16`, or `ViT`. The command prints a JSON object with the predicted class label, model confidence, model name, and compute device. Outputs are experimental and are not suitable for real-world authenticity decisions; see [MODEL_CARD.md](./MODEL_CARD.md).
