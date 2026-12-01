# PixelGuard

A deep learning demo that flags potentially manipulated images and highlights suspicious areas.
Results are indications only, not forensic proof.

## Features
- Image-level manipulation score and decision
- Pixel-level suspicious-area overlay and predicted mask
- Error Level Analysis (ELA) as a supporting visual (not used by the model)
- Gradio web interface

## How it works
- **Model:** U-Net with an ImageNet-pretrained ResNet34 encoder, with a segmentation output
  (mask) and a classification output (image score). All layers are fine-tuned.
- **Input:** RGB images. Training uses 512x512 crops with JPEG recompression, flips and rotations.
- **Loss:** mask BCE + Dice (on crops containing manipulation) + image-level BCE.
- **Inference:** overlapping 512x512 tiles. The image score is the highest tile score.

## Dataset
CASIA v2 with corrected ground-truth masks
([source](https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth)):
7,491 authentic and 5,123 manipulated images. The train/validation split is grouped by source
image IDs parsed from the filenames, with about 15% for validation.
The dataset and trained weights are not included in this repository.

## Validation results
| Metric | Value |
|---|---|
| Balanced accuracy | 91.6% |
| False positive rate | 11.9% |
| Pixel F1 (manipulated images only) | 0.506 |

These are **validation** results. The same split was used to select the model and both decision
thresholds, so they are not an independent test and may be optimistic.

## Setup (Windows, NVIDIA GPU)
Developed with Python 3.13 on an RTX 5060.

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt

## Training
Arrange the dataset as follows. Masks are named `<tampered_filename>_gt.png`.

    data/CASIA2/Au/      authentic images
    data/CASIA2/Tp/      manipulated images
    data/CASIA2/mask/    ground-truth masks (white = manipulated)

    python train.py

The best model is saved to `models/best_model.pth`.

## Run the app
Requires a trained model at `models/best_model.pth`.

    python app.py

Upload limit: 15 MB and 12 megapixels.

## Limitations
- Localization is moderate: highlighted areas can be wrong or incomplete.
- Authentic images can be flagged as manipulated.
- Not evaluated on an independent test dataset.
- Performance may drop on images from other sources, heavily compressed images, or AI-edited images.
- The model score is not a calibrated probability.

## Future work
- Evaluate on separate datasets such as Columbia and COVERAGE
- Compare the RGB baseline with noise-residual features

## AI assistance
This project was built with AI assistance, including the code, interface, documentation and
setup troubleshooting. The dataset preparation, training and app runs were done on my own machine.
