# AI Zen Worksheet Dataset

**Stage 3 dataset** for the MSc Deep Learning CA01 project:  
*AI Zen Tutor — Handwritten Maths Recognition with Sticker-Based Emotion Feedback for Adaptive Learning*

Project documentation: [`../README.md`](../README.md) · Assessment notes: [`../docs/CA01_PLAN.md`](../docs/CA01_PLAN.md)

---

## What this folder contains

This is a **fully synthetic**, privacy-safe collection of primary-school maths **worksheet images**. Each sample simulates a learner completing a practice sheet with:

- Printed maths questions on an **original 2-column template** (not a commercial worksheet)
- **Handwritten answers** composited from `Raw_data/Maths Handwritten/dataset`
- **Learner-selected emotion cues** at the footer — OpenMoji stickers (`Raw_data/color/72x72/`) or hand-drawn doodles
- Realistic student behaviour: multiple questions answered, answers in/out/wrong box, scribbles, eraser marks, cross-outs
- **Real-world capture augmentations** (blur, lighting, lined/graph paper, etc.)
- **Rule-based tutoring labels** (`support_level`, `feedback_type`, `feedback_message`)

Emotion cues are **learner-selected stickers/drawings** — not detected emotions.  
`support_level` is a **rule-based tutoring indicator**, not a clinical diagnosis.

---

## Dataset size

| Item | Count |
|------|------:|
| **Full worksheet images** | **2,000** |
| Math answer crops (`cropped_math_answers/`) | 2,000 |
| Emotion crops (`cropped_emotion_stickers/`) | 2,000 |
| Metadata rows (`labels.csv`) | 2,000 |
| **Train split** | 1,399 (70%) |
| **Validation split** | 300 (15%) |
| **Test split** | 301 (15%) |

**Image size:** ~800 × 1000 px (worksheets) · 128 × 128 px (crops)  
**Generation seed:** 42 · **Real-world augmentations:** enabled

---

## Folder structure

```
AI_Zen_Worksheet_Dataset/
├── worksheet_images/           # sample_000001.png … sample_002000.png
├── cropped_math_answers/       # Handwritten target-answer crops
├── cropped_emotion_stickers/   # Footer emotion sticker/drawing crops
├── labels.csv                  # All 2,000 samples + metadata
├── train.csv                   # Training split
├── val.csv                     # Validation split
├── test.csv                    # Test split (hold out for final evaluation)
├── dataset_summary.json        # Class & distribution statistics
├── generation_info.json        # Run parameters + Stage 1/2 alignment
├── preview_grid.png            # 12-sample visual preview
├── preview_augment_examples.png
└── README.md                   # This file
```

---

## Data sources (aligned with Stage 1 & 2)

| Source | Path | Used for |
|--------|------|----------|
| Handwritten Math Symbols | `../Raw_data/Maths Handwritten/dataset` | Answer digits/operators (8,836 images) |
| OpenMoji | `../Raw_data/color/72x72/` | Emotion stickers (53 PNGs, 6 classes) |

Stage 3 worksheets are built from the **same Raw_data assets** used to train Stage 1 (math) and Stage 2 (emotion) models.

---

## Worksheet content (summary)

| Feature | Details |
|---------|---------|
| Questions per sheet | 3–5 simple arithmetic (+, −, ×, ÷) |
| Questions answered per sheet | 1–5 (mean ~2.8; most sheets have 3 answered) |
| Target answer placement | in_box (948) · scribble (418) · outside_box (373) · wrong_box (261) |
| Emotion mode | sticker (997) · hand-drawn (1003) |
| Correct target answers | ~43.4% |
| Support levels | low (686) · medium (933) · high (381) |

**Emotion classes:** happy, sad, angry, worried, confused, neutral

---

## Key label columns (`labels.csv`)

| Column | Description |
|--------|-------------|
| `sample_id` | e.g. `sample_000001` |
| `worksheet_image_path` | Full worksheet PNG |
| `math_crop_path` | Cropped target answer |
| `emotion_crop_path` | Cropped footer emotion cue |
| `question_text` | Target question (e.g. `3 × 2 = ?`) |
| `correct_answer` / `student_answer` / `is_correct` | Target maths labels |
| `emotion_label` / `emotion_mode` | Emotion class + sticker or drawing |
| `support_level` | `low` / `medium` / `high` (rule-based) |
| `feedback_type` / `feedback_message` | Adaptive tutor response |
| `target_placement` | `in_box`, `outside_box`, `wrong_box`, `scribble` |
| `num_questions_answered` | How many questions have student ink |
| `augmentation_tags` | e.g. `blur\|paper_lined\|math_blur` |
| `raw_data_math_dir` | Path to math symbol source |
| `raw_data_emotion_dir` | Path to OpenMoji source |
| `emotion_sticker_file` | OpenMoji PNG used (or `procedural_drawing`) |
| `target_symbol_files` | Pipe-separated paths to digit PNGs for target answer |

See `dataset_summary.json` for full distributions.

---

## How to regenerate

From the project root:

```bash
pip install -r requirements.txt
python dataset_generation.py --num_samples 2000 --seed 42 --real_world_augment --no_fetch_openmoji
```

Defaults automatically use `Raw_data/Maths Handwritten/dataset` and `Raw_data/color/72x72/`.

Preview only (12 samples):

```bash
python dataset_generation.py --preview_only --real_world_augment --seed 42
```

---

## Usage in CA01 (Stage 3)

Stage 3 is the **integration/demo layer** — not a third separate DL model. The three CA01 models are trained mainly on Stage 1:

1. Train and compare **Custom CNN**, **VGG16**, and **ResNet50** on `Raw_data` maths symbols (Stage 1)  
2. Adapt the **best model** (or a smaller CNN) for OpenMoji emotions (Stage 2)  
3. Run both classifiers on `cropped_math_answers/` and `cropped_emotion_stickers/` from this dataset  
4. Combine predictions with rule-based logic → `support_level` + feedback  
5. Evaluate on **`test.csv` only** for final report metrics  

---

## Ethics

- No real children's faces  
- Original synthetic worksheet layouts (no copyrighted publisher templates)  
- Emotion images = learner-selected cues only  
- Do not infer dysgraphia, autism, or any medical/psychological condition from this data  

---

## License & attribution

- **OpenMoji:** [CC BY-SA 4.0](https://openmoji.org/)  
- **Handwritten Math Symbols:** [Kaggle dataset terms](https://www.kaggle.com/datasets/sagyamthapa/handwritten-math-symbols)  
- **Generated worksheets:** original synthetic assets for academic use  
