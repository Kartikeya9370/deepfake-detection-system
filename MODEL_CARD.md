# Model card: Deepfake Detection System

## Model and project summary

This repository is an educational notebook that compares a SmallCNN baseline with pretrained ResNet18, VGG16, and Vision Transformer image classifiers on a Kaggle-hosted DeepFake vs Real dataset. The notebook and historical validation results are research artifacts, not a released or production-ready detector. This card does not claim that any model generalizes to real-world media.

## Intended use

- Reproduce and learn from a controlled image-classification experiment.
- Compare model behavior on the notebook's validation split.
- Discuss limitations of dataset-based deepfake detection.

## Out-of-scope use

Do not use these models or results to decide whether a real person's media is authentic, to moderate or remove content, to assess identity or intent, or to make employment, legal, financial, or safety decisions. Do not use the project as forensic evidence or a production service. No deployment, API, or operational monitoring is provided.

## Data and evaluation

The notebook downloads the DeepFake vs Real 60K dataset through KaggleHub. Access may require accepting dataset terms. The notebook's recorded figures are historical validation metrics from saved notebook output and have not been independently reproduced as a held-out benchmark. Validation results can overstate performance when examples, generators, compression, or acquisition conditions overlap across splits.

## Risks and limitations

- **Dataset bias:** The dataset may overrepresent particular generators, image sources, identities, demographics, editing pipelines, or compression patterns. The repository has not established balanced subgroup coverage.
- **Generalization:** Performance on this dataset does not establish accuracy on new generators, video frames, social-media recompression, screenshots, or changing generation methods.
- **False decisions:** Both false positives and false negatives are possible. A false positive can wrongly label authentic media; a false negative can miss manipulated media.
- **Explainability:** The notebook does not provide calibrated probabilities, explanations, or a validated uncertainty estimate.
- **Reproducibility:** Training can take hours and depends on compute, library versions, dataset access, and notebook settings. Stored validation outputs are not a fresh independent evaluation.

## Privacy

The workflow is designed to use the public dataset and does not require user-uploaded personal images. Do not submit private, sensitive, or identifiable media to this notebook. Dataset access and processing should follow Kaggle's terms and applicable privacy requirements. The project does not define retention controls for user-provided data.

## Bias and fairness

No demographic fairness evaluation or subgroup performance audit is included. Do not infer equal error rates across people or groups. Any future evaluation would need lawful, consented, representative data and a documented review process before claims could be made.

## Human review and deployment limits

This repository is for classroom and research exploration only. It has not been validated for consequential decisions and must not be deployed as an authenticity verifier. Treat outputs as experimental signals that require independent evidence and qualified human review; never present a prediction as proof.
