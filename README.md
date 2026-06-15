# AI Zen Tutor

**Handwritten maths recognition with sticker-based emotion feedback for adaptive learning.**

A deep learning pipeline that reads handwritten answers and learner-selected emotion cues from primary-school maths worksheets, then produces rule-based tutoring feedback. The repository includes a synthetic worksheet dataset generator, source data integrations, and planned model training and deployment components.

---

## Overview

AI Zen Tutor targets a practical classroom scenario: a learner completes a maths worksheet, selects how they feel about the task using a sticker or doodle, and a system reads both signals to suggest an appropriate level of support.

The project is built in three layers:

| Layer | Purpose |
|-------|---------|
| **Symbol recognition** | Classify handwritten digits and operators (`0–9`, `+`, `-`, `×`, `÷`, `=`) |
| **Emotion cue recognition** | Classify learner-selected stickers or drawings (`happy`, `sad`, `angry`, `worried`, `confused`, `neutral`) |
| **Worksheet integration** | Run both classifiers on realistic synthetic worksheets and generate adaptive feedback |

```
  ┌─────────────────────┐     ┌─────────────────────┐
  │ Handwritten Math    │     │ OpenMoji stickers   │
  │ Symbols (Kaggle)    │     │ + procedural doodles│
  └──────────┬──────────┘     └──────────┬──────────┘
             │                             │
             └─────────────┬───────────────┘
                           ▼
                dataset_generation.py
                           │
                           ▼
              AI_Zen_Worksheet_Dataset/
                2,000 synthetic worksheets
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
      Maths classifier            Emotion classifier
      (Custom CNN /               (best architecture
       VGG16 / ResNet50)          transferred from Stage 1)
             │                           │
             └─────────────┬─────────────┘
                           ▼
                 Rule-based tutor logic
                  support_level + feedback
                           │
                           ▼
                    Web demo (planned)
```

---

## Features

### Synthetic worksheet generator
- Original 2-column primary-school layout (no copyrighted publisher templates)
- 3–5 arithmetic questions per sheet with realistic student behaviour
- Handwritten answers composited from real symbol crops
- OpenMoji stickers or procedural hand-drawn emotion doodles
- Capture-style augmentations: blur, lighting, lined/graph paper, perspective, JPEG noise, and more
- Full metadata and train/val/test splits with provenance tracking

### Model stack (planned)
Three image classifiers compared on handwritten maths symbols:

| Model | Approach |
|-------|----------|
| **Custom CNN** | Lightweight convolutional network built from scratch |
| **VGG16** | Transfer learning with ImageNet pre-trained weights |
| **ResNet50** | Deeper residual network with transfer learning |

The best-performing architecture is then adapted for emotion cue classification. Both models are integrated on worksheet crops for the end-to-end demo.

### Privacy and ethics
- No real children's faces or identifiable data
- Emotion inputs are **learner-selected cues**, not inferred emotional states
- Support levels are **rule-based tutoring indicators**, not clinical diagnoses

---

## Datasets

### Source data (`Raw_data/`)

| Dataset | Location | Contents |
|---------|----------|----------|
| Handwritten Math Symbols | `Raw_data/Maths Handwritten/dataset/` | 8,836 symbol images across 15 Kaggle classes |
| OpenMoji | `Raw_data/color/72x72/` | 53 emotion sticker PNGs mapped to 6 classes |

**Math classes used:** `0–9`, `+`, `-`, `×`, `÷`, `=`  
**Emotion classes:** `happy`, `sad`, `angry`, `worried`, `confused`, `neutral`

### Generated dataset (`AI_Zen_Worksheet_Dataset/`)

| Item | Count |
|------|------:|
| Full worksheet images | 2,000 |
| Math answer crops | 2,000 |
| Emotion crops | 2,000 |
| Train / val / test split | 1,399 / 300 / 301 |

See [`AI_Zen_Worksheet_Dataset/README.md`](AI_Zen_Worksheet_Dataset/README.md) for schema, distributions, and label reference.

---

## Quick start

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
git clone <repository-url>
cd smile_ID
pip install -r requirements.txt
```

### Generate a preview (12 samples)

```bash
python dataset_generation.py --preview_only --real_world_augment --seed 42
```

### Generate the full dataset

```bash
python dataset_generation.py --num_samples 2000 --seed 42 --real_world_augment --no_fetch_openmoji
```

Paths default to `Raw_data/` when present. Output is written to `AI_Zen_Worksheet_Dataset/`.

### CLI reference

| Flag | Description |
|------|-------------|
| `--num_samples N` | Number of worksheets to generate (default: 500) |
| `--preview_only` | Generate 12 samples for visual inspection |
| `--real_world_augment` | Apply capture-style augmentations |
| `--math_symbols_dir PATH` | Handwritten symbol dataset root |
| `--emotion_dir PATH` | Custom emotion sticker folder |
| `--output_dir PATH` | Output directory (default: `AI_Zen_Worksheet_Dataset`) |
| `--seed N` | Random seed for reproducibility |
| `--no_fetch_openmoji` | Skip auto-download; use local OpenMoji only |

---

## Project structure

```
smile_ID/
├── README.md
├── requirements.txt
├── dataset_generation.py       # Worksheet dataset generator
├── augmentations.py            # Real-world capture augmentations
├── Raw_data/
│   ├── Maths Handwritten/dataset/
│   └── color/72x72/
├── AI_Zen_Worksheet_Dataset/   # Generated output (2,000 samples)
├── models/                     # Planned — classifier training scripts
│   ├── custom_cnn/
│   ├── vgg16_transfer/
│   ├── resnet50_transfer/
│   └── emotion_classifier/
├── app/                        # Planned — Streamlit/Gradio demo
└── docs/
    └── CA01_PLAN.md            # Academic assessment notes
```

---

## Worksheet design

Each generated worksheet includes:

- Name and date header
- Section title (e.g. *Practice: Multiplication Facts*)
- 3–5 questions in a 2-column grid with numbered badges
- One target question with a composited handwritten answer
- Optional scratch work, eraser marks, cross-outs, and repeated attempts
- Footer panel: *"How do I feel about today's maths?"* with sticker or drawing
- Variable student behaviour: answers in box, outside box, wrong box, or scribble

Question types cover addition, subtraction, multiplication, and division.

---

## Labels and feedback logic

Each sample in `labels.csv` records the full worksheet context:

- **Maths:** question text, correct/student answer, correctness, symbol provenance
- **Emotion:** class label, sticker vs drawing mode, source file path
- **Behaviour:** attempt count, placement, cross-outs, eraser marks, scribbles
- **Tutoring:** `support_level` (`low` / `medium` / `high`), `feedback_type`, `feedback_message`
- **Augmentation:** pipe-separated capture effect tags
- **Provenance:** paths to source math symbols and OpenMoji files used

Support levels are assigned by rule-based logic combining answer correctness, emotion cue, and attempt patterns — not by clinical assessment.

---

## Augmentations

Enabled with `--real_world_augment`. See [`augmentations.py`](augmentations.py).

| Effect | Simulates |
|--------|-----------|
| `paper_lined` / `paper_graph` | Notebook or graph paper background |
| `blur` | Out-of-focus capture |
| `poor_illumination` | Shadows and uneven lighting |
| `color_cast` | Pen or paper colour tint |
| `noise` / `jpeg` | Sensor grain and compression |
| `perspective` / `rotation` | Angled or tilted photos |
| `ghosting` | Ink bleed-through |
| `math_blur` / `math_noise` | Extra degradation on answer crops |

---

## Preprocessing

```python
from dataset_generation import preprocess_for_dl
from pathlib import Path

tensor = preprocess_for_dl(
    Path("AI_Zen_Worksheet_Dataset/cropped_math_answers/sample_000001_math.png"),
    size=(128, 128),
    normalize=True,
)
```

---

## Roadmap

| Component | Status |
|-----------|--------|
| Synthetic worksheet generator | Complete |
| Real-world augmentations | Complete |
| 2,000-sample dataset with splits | Complete |
| Custom CNN training (math symbols) | Planned |
| VGG16 transfer learning (math symbols) | Planned |
| ResNet50 transfer learning (math symbols) | Planned |
| Emotion classifier (architecture transfer) | Planned |
| Worksheet pipeline + web demo | Planned |

---

## Data sources

| Dataset | Source | Licence |
|---------|--------|---------|
| Handwritten Math Symbols | [Kaggle](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols) | Kaggle dataset terms |
| OpenMoji | [openmoji.org](https://openmoji.org/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| Generated worksheets | This repository | Academic use |

To re-download source data:

```bash
# Math symbols (Kaggle CLI)
kaggle datasets download -d sagyamthapa/handwritten-math-symbols
unzip handwritten-math-symbols.zip -d "Raw_data/Maths Handwritten"

# OpenMoji — https://openmoji.org/download (PNG, Color, 72×72)
```

---

## Documentation

- [`AI_Zen_Worksheet_Dataset/README.md`](AI_Zen_Worksheet_Dataset/README.md) — generated dataset reference
- [`docs/CA01_PLAN.md`](docs/CA01_PLAN.md) — academic assessment plan and report structure

---

## Licence and attribution

- **OpenMoji** — [CC BY-SA 4.0](https://openmoji.org/). Credit [OpenMoji.org](https://openmoji.org/) in publications and derivatives.
- **Handwritten Math Symbols** — subject to [Kaggle dataset terms](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols).
- **Generated worksheets and project code** — original work for academic research and education.

---

## References

1. Sagyam Thapa, *Handwritten Math Symbols*, Kaggle — https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols  
2. HfG Schwäbisch Gmünd, *OpenMoji* — https://github.com/hfg-gmuend/openmoji
