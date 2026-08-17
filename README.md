# Student Attentiveness Detection

A two-stage pipeline that detects student attentiveness levels from webcam video using facial emotion recognition and behavioral features.

## Overview

The system works in two stages:

1. **Emotion Classifier** — A dual-stream CNN (raw image + Local Binary Pattern texture stream, with channel and spatial attention modules, built on an InceptionResnetV1 backbone) trained on FER2013 to classify 7 emotions.
2. **Attentiveness Classifier** — An XGBoost model trained on 11 engineered features per frame — Eye Aspect Ratio (EAR), Yawn Aspect Ratio (YAR), head pose angles (x, y), and the 7 emotion probabilities from stage 1 — to classify attentiveness into 3 levels: Not Attentive, Moderate, Highly Attentive.

## Results

**Emotion model (FER2013):** 72.14% validation accuracy (epoch 37)

**Attentiveness model — comparison across 4 classifiers:**

| Model | Accuracy | AUROC |
|---|---|---|
| Decision Tree | 72.94% | 79.30% |
| Random Forest | 78.82% | 92.21% |
| SVM | 77.65% | 91.10% |
| **XGBoost (best)** | **80.00%** | **91.34%** |

**Per-class performance (XGBoost):**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Not Attentive | 0.90 | 0.84 | 0.87 |
| Moderate | 0.63 | 0.68 | 0.65 |
| Highly Attentive | 0.84 | 0.84 | 0.84 |

The model separates "Not Attentive" and "Highly Attentive" cleanly, but the "Moderate" class is harder to distinguish — this is expected, since moderate attentiveness sits on a behavioral spectrum between the two extremes rather than being a visually distinct state.

## Dataset

- 849 labeled frames extracted from a 15-minute webcam recording of one subject
- Class distribution: Not Attentive 28.3%, Moderate 27.9%, Highly Attentive 43.8%
- **Evaluation split:** time-based, not random — trained on the first 679 frames (0–679, chronologically earliest) and tested on the last 170 frames (679–849). This was a deliberate choice to confirm the model generalizes across time rather than memorizing patterns from frames it has already seen nearby in the video.

## Repo structure

```
notebooks/
├── Emotion_detection_model.ipynb   # FER2013 CNN training (emotion classifier)
└── student_attentiveness.ipynb     # feature extraction + XGBoost training/eval
src/
└── webcam.py                       # real-time webcam inference demo
```

Trained model weights (`.pth`, `.pkl`, `.json`) and raw video/feature files are not included in this repo due to size — they're intentionally excluded via `.gitignore`. The notebooks contain the full training and evaluation code end-to-end.

## How it works (webcam demo)

`src/webcam.py` runs the full pipeline live: detects a face, extracts the 11 features per frame (facial landmarks via dlib for EAR/YAR/pose, emotion probabilities from the CNN), and classifies attentiveness in real time using the trained XGBoost model.

## Limitations

- Trained and evaluated on a single subject — hasn't been validated across multiple people, lighting conditions, or camera setups
- The "Moderate" attentiveness class is the weakest point in the model (lower precision/recall than the other two classes)
- Emotion model accuracy (72.14%) is a ceiling on how much signal the attentiveness classifier can extract from expressions

## Tech stack

Python, PyTorch, XGBoost, scikit-learn, dlib, OpenCV, facenet-pytorch
