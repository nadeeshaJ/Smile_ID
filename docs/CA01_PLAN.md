# CA01 Assessment Plan

**Module:** B9AI104 · Deep Learning  
**Assessment:** CA01 (40%) · Submission: Week 7  
**Project:** AI Zen Tutor — Handwritten Maths Recognition with Sticker-Based Emotion Feedback for Adaptive Learning

This document covers academic assessment requirements. For project setup and usage, see the main [`README.md`](../README.md).

---

## Report thesis

> Compare three image classifiers — Custom CNN, VGG16 transfer learning, and ResNet50 transfer learning — on handwritten maths symbols, extend the best architecture to emotion cues, then integrate both in a worksheet demo for adaptive tutoring feedback.

---

## Three models vs three data stages

The assignment requires **three deep learning image classification models**. The project uses **three data stages** to organise training, comparison, and deployment.

### Models (CA01 requirement)

| Model | Type | Primary training data |
|-------|------|----------------------|
| **Custom CNN** | Built from scratch (3–4 conv blocks + dense head) | Stage 1 maths symbols |
| **VGG16** | Transfer learning (ImageNet weights, fine-tuned head) | Stage 1 maths symbols |
| **ResNet50** | Transfer learning (ImageNet weights, fine-tuned head) | Stage 1 maths symbols |

Train and evaluate all three on Stage 1 with the same preprocessing, splits, and metrics. After comparison, adapt the best model (or a smaller CNN) for Stage 2 emotion stickers. Stage 3 worksheets serve as the integration/demo layer — not a third separate DL model.

### Data stages

#### Stage 1 — Math symbol recognition

| Item | Detail |
|------|--------|
| Dataset | `Raw_data/Maths Handwritten/dataset` |
| Task | Classify `0–9`, `+`, `-`, `×`, `÷`, `=` |
| Models | Custom CNN · VGG16 · ResNet50 (all compared here) |
| Report focus | Preprocessing, architecture design, model comparison |

#### Stage 2 — Emotion cue recognition

| Item | Detail |
|------|--------|
| Dataset | `Raw_data/color/72x72/` + procedural drawings |
| Task | Classify `happy`, `sad`, `angry`, `worried`, `confused`, `neutral` |
| Model | Best Stage 1 architecture (or lighter Custom CNN) |
| Note | Learner-selected cues only — not emotion detection or diagnosis |

#### Stage 3 — Worksheet integration

| Item | Detail |
|------|--------|
| Dataset | `AI_Zen_Worksheet_Dataset/` (2,000 samples) |
| Approach | Pipeline: maths model + emotion model → rule-based feedback |
| Evaluation | Hold out `test.csv` for final metrics |

---

## Marking criteria alignment

| Criterion | Weight | How this project addresses it |
|-----------|-------:|------------------------------|
| Preprocessing | 20% | Shared pipeline for all three models on Stage 1; augmentation documented |
| Model choice | 25% | Justify Custom CNN vs VGG16 vs ResNet50 |
| Architecture | 25% | Layer diagrams and design rationale for each model |
| Evaluation | 15% | Side-by-side metrics; generalisation on worksheet crops |
| Results | 15% | Confusion matrices, training curves, error analysis |

---

## Evaluation plan

| Phase | Comparison | Metrics |
|-------|------------|---------|
| Stage 1 (main) | Custom CNN vs VGG16 vs ResNet50 | Accuracy, F1, confusion matrix, training curves |
| Stage 1 → worksheets | Best model on Kaggle vs worksheet crops | Domain shift / generalisation |
| Stage 2 | Best architecture on emotion classes | F1 per class; sticker vs drawing |
| Stage 3 demo | Integrated pipeline on `test.csv` | Combined predictions vs rule-based labels |

---

## Suggested report structure

1. **Model architecture background** — CNN fundamentals; Custom CNN, VGG16, ResNet50 with diagrams
2. **Dataset implementation** — Stages 1–3, preprocessing, splits, augmentations
3. **Deep learning design** — Hyperparameters, training curves, screenshots
4. **Comparison & validation** — Three-model comparison on Stage 1; Stage 2 transfer; Stage 3 demo
5. **Results & elaboration** — Tables, confusion matrices, error analysis
6. **Application deployment** — Web app description and demo screenshots
7. **Bibliography & ethics** — Dataset licences; no medical or diagnostic claims

---

## Deployment requirement

Planned Streamlit or Gradio demo:

1. Upload worksheet image (or math + emotion crops)
2. Run best maths model and emotion model
3. Apply rule-based logic → `support_level` + `feedback_message`
4. Display results in an AI Zen Tutor UI

---

## Progress tracker

| Item | Status |
|------|--------|
| Raw_data math symbols | Complete |
| Raw_data OpenMoji | Complete |
| Synthetic worksheet dataset (2,000) | Complete |
| Multi-question / wrong-box / scribble behaviour | Complete |
| Real-world augmentations | Complete |
| Provenance columns in `labels.csv` | Complete |
| Custom CNN — Stage 1 | Planned |
| VGG16 — Stage 1 | Planned |
| ResNet50 — Stage 1 | Planned |
| Emotion classifier — Stage 2 | Planned |
| Worksheet pipeline + web app — Stage 3 | Planned |

---

## Ethics (report section)

- No real children's faces
- Emotion cues are learner-selected stickers/drawings
- `support_level` is rule-based tutoring logic, not a clinical diagnosis
- Do not use the [Mendeley dysgraphia dataset](https://data.mendeley.com/datasets/39hr8dx76p/1) to label children in the main pipeline
- Worksheet layouts are original synthetic assets

---

## References

1. Handwritten Math Symbols — https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols  
2. OpenMoji — https://github.com/hfg-gmuend/openmoji  
3. Dysgraphia dataset (reference only) — https://data.mendeley.com/datasets/39hr8dx76p/1
