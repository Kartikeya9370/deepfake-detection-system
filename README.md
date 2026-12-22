# DeepFake Detection System

[![CI](https://github.com/Kartikeya9370/deepfake-detection-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Kartikeya9370/deepfake-detection-system/actions/workflows/ci.yml)

A notebook workflow for binary real/fake image classification, comparing a SmallCNN baseline with pretrained ResNet18, VGG16, and Vision Transformer models.

## At a glance

- **Task:** classify one image as `Fake` or `Real`.
- **Data:** the [DeepFake vs Real 60K dataset](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k), downloaded with KaggleHub and split 80/10/10 with a fixed seed.
- **Models:** a SmallCNN trained from scratch, plus ImageNet-pretrained ResNet18, VGG16, and ViT-Small (`vit_small_patch16_224` from timm), each trained head-only and then fine-tuned.
- **Outputs:** checkpoints, a validation metrics table, run metadata, and a command-line tool that classifies a single image.

## Pipeline

```text
KaggleHub download -> find ImageFolder root -> seeded 80/10/10 split
   -> transforms: resize to 224, random flip (train only), ImageNet normalization
   -> train SmallCNN | ResNet18 | VGG16 | ViT
        (AdamW, mixed precision on CUDA, keep the epoch with the best validation ROC AUC)
   -> validation metrics table and chart
   -> artifacts/: checkpoints, meta.json, validation_metrics.csv, experiment_metadata.json
   -> inference.py: one image -> JSON label and confidence
```

## Project structure

| Path | Purpose |
| --- | --- |
| [Deepfake_Detection.ipynb](./Deepfake_Detection.ipynb) | Canonical notebook: download, training, validation, artifact export |
| [inference.py](./inference.py) | Classifies one image with a saved checkpoint |
| [tests/](./tests) | CPU-only tests for the inference CLI and notebook/CLI checkpoint compatibility |
| [MODEL_COMPARISON.md](./MODEL_COMPARISON.md) | Recorded validation metrics, run context, limitations, dataset provenance |
| [MODEL_CARD.md](./MODEL_CARD.md) | Intended use, risks, and deployment limits |
| `requirements.txt`, `requirements-dev.txt` | Runtime dependencies; test and lint tools |
| [.github/workflows/ci.yml](./.github/workflows/ci.yml) | Lint and tests on every push to `main` and every pull request |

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

See [MODEL_COMPARISON.md](./MODEL_COMPARISON.md) for the recorded historical validation metrics, their limitations, and dataset provenance. Those metrics come from saved output in the original notebook; they have not been reproduced with the current notebook.

Read the [model card](./MODEL_CARD.md) for intended use, dataset and evaluation limits, privacy and bias risks, and the explicit non-deployment boundary.

Model checkpoints and inference metadata are written under `artifacts/checkpoints/`. After the validation cell runs, the notebook also writes `artifacts/validation_metrics.csv` and `artifacts/experiment_metadata.json`; the metadata records the UTC run time, dataset, classes and positive class, fixed seed, split fractions and sample counts, full training configuration, validation metrics, and artifact paths. The `artifacts/` directory is ignored by Git.

## Recorded results

Historical validation metrics from one run of the original notebook on a Tesla T4 GPU, copied from [MODEL_COMPARISON.md](./MODEL_COMPARISON.md):

| Model | Validation accuracy | Validation F1 (Real class) | Validation ROC AUC |
| --- | ---: | ---: | ---: |
| ResNet18 | 0.9991 | 0.9991 | 1.0000 |
| VGG16 | 0.9981 | 0.9981 | 1.0000 |
| ViT | 0.9961 | 0.9962 | 1.0000 |
| SmallCNN | 0.8926 | 0.9038 | 0.9883 |

That run used 57,071 images (45,656 train / 5,707 validation / 5,708 test) and capped each epoch at 300 batches of 32. These are validation scores that were also used for model selection, from a single seed, and the held-out test split was not evaluated. The near-perfect scores call for a duplicate and leakage check before any claim about generalization. The F1 column describes the `Real` class because of a since-fixed positive-class lookup; see MODEL_COMPARISON.md for details.

## Single-image inference

After running the notebook's checkpoint and metadata export cell, classify one image with:

```bash
python inference.py path/to/image.jpg --model ResNet18
```

Choose `SmallCNN`, `ResNet18`, `VGG16`, or `ViT`. Add `--checkpoint-dir` if the checkpoints are not in `artifacts/checkpoints`, and `--device cpu` or `--device cuda` to override the automatic device choice. The command prints a JSON object with the predicted class label, model confidence, model name, and compute device. The confidence is an uncalibrated softmax score. Outputs are experimental and are not suitable for real-world authenticity decisions; see [MODEL_CARD.md](./MODEL_CARD.md).

## Tests and linting

The tests run on a CPU and need neither the dataset nor a trained checkpoint: they build models with random weights. They check the inference CLI's output and error handling, and that a checkpoint saved by the notebook's model definitions loads into the CLI's architectures. They do not measure detection accuracy.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest
```

GitHub Actions runs the same commands with CPU-only PyTorch on every push to `main` and every pull request.

## Limitations

- Results are validation metrics from one historical run; they have not been reproduced with the current notebook, and there are no repeated seeds or confidence intervals.
- The dataset has not been audited for duplicates, near-duplicates, or source overlap between splits.
- The models classify single still images; they do not analyze video or temporal artifacts.
- No robustness testing against compression, resizing, or unseen generators.
- Not suitable for authenticity decisions about real people's media; see the [model card](./MODEL_CARD.md).
