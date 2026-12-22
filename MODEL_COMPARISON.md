# Model comparison report

## Scope and provenance

This report compares the four image classifiers in the project notebook: SmallCNN, ResNet18, VGG16, and Vision Transformer (ViT). It covers binary real/fake image classification; it does not evaluate temporal video detection.

The values below are copied from the recorded `best_f1` validation-results output in the original notebook at commit [e3a3e830cf16ce0a33c1a7d6a12cf3907b688d0a](https://github.com/Kartikeya9370/deepfake-detection-system/blob/e3a3e830cf16ce0a33c1a7d6a12cf3907b688d0a/Deepfake_Detection_System-2.ipynb%202). They are historical notebook output, not a fresh run of the current notebook. Treat them as a record of that run, not as independently reproduced benchmark results.

## Recorded validation metrics

| Model | Validation accuracy | Validation F1 (Real class) | Validation ROC AUC |
| --- | ---: | ---: | ---: |
| ResNet18 | 0.9991 | 0.9991 | 1.0000 |
| SmallCNN | 0.8926 | 0.9038 | 0.9883 |
| VGG16 | 0.9981 | 0.9981 | 1.0000 |
| ViT | 0.9961 | 0.9962 | 1.0000 |

These are validation metrics from the notebook's recorded model-selection run. They are not test-set metrics and should not be read as evidence of real-world deepfake detection performance. The canonical notebook includes code to calculate validation metrics when it is run; its results have not been generated or checked as part of this report.

### Positive class used for F1

The dataset's class folders are named `Fake` and `Real`. The original notebook looked up a lowercase `fake` class, did not find it, and fell back to class index 1; its output prints `Positive class used: Real`. The recorded F1 is therefore the F1 score of the `Real` class, not of the `Fake` class. Accuracy and ROC AUC are the same whichever class is treated as positive. The current notebook matches the class name case-insensitively, so future runs report precision, recall, and F1 for the `Fake` class and record the choice in `experiment_metadata.json`.

## Historical run context

These facts come from the saved output of the same historical notebook:

- **Hardware:** one Tesla T4 GPU (Google Colab).
- **Data:** 57,071 images in two classes (`Fake`, `Real`), split 80/10/10 with a seeded `random_split` into 45,656 training, 5,707 validation, and 5,708 test images. The test split was not evaluated.
- **Training budget:** each epoch was capped at 300 batches of 32 images, so one epoch saw at most 9,600 of the 45,656 training images. SmallCNN trained for 4 epochs; ResNet18, VGG16, and ViT trained for 2 head-only epochs followed by 2 full fine-tuning epochs.
- **Model selection:** the table takes each model's best-F1 epoch. That was the last epoch for ResNet18, VGG16, and SmallCNN, and the first fine-tuning epoch (epoch 3 of 4) for ViT.
- **Time:** summed epoch time (training plus validation) was 1,089.1 s for ResNet18, 1,092.2 s for SmallCNN, 1,120.5 s for ViT, and 1,169.0 s for VGG16.

## Limitations

- The recorded values come from one historical run. The report has no repeated seeds, confidence intervals, or significance analysis.
- Validation data was used for model selection. The project notebook documents a dataset-integrity concern, so this report does not claim an independent final test benchmark.
- The near-perfect scores warrant investigation for leakage, duplicates, or other dataset artifacts before drawing conclusions about generalization.
- The comparison is limited to image classifiers and the dataset's labels. It does not evaluate video frame consistency, temporal artifacts, unseen sources, or robustness to transformations.
- The clean notebook's reproducible evaluation path has not yet been run end to end. Hardware, dependency versions, data access, and training settings may change future results.

## Dataset provenance

The notebook obtains the dataset through KaggleHub using the Kaggle dataset handle [prithivsakthiur/deepfake-vs-real-60k](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k). The dataset is not committed to this repository. Access may require a Kaggle account and acceptance of the dataset's terms; consult the Kaggle page for its current description, license, and conditions. This repository does not independently verify the source images, labels, consent, or dataset composition.
