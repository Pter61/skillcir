# [NeurIPS 2026] SkillCIR: Intent-Guided Skill Composition for Training-Free Composed Image Retrieval

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS%202026-Accepted-7c3aed)](https://neurips.cc/virtual/2026/poster/149869)
[![Paper PDF](https://img.shields.io/badge/OpenReview-PDF-b31b1b)](https://openreview.net/pdf?id=mabFRBx8a2)
[![OpenReview](https://img.shields.io/badge/OpenReview-Forum-8c1b13)](https://openreview.net/forum?id=mabFRBx8a2)
[![NeurIPS Poster](https://img.shields.io/badge/NeurIPS%202026-Official%20Page-2563eb)](https://neurips.cc/virtual/2026/poster/149869)
[![PyPI](https://img.shields.io/pypi/v/skillcir)](https://pypi.org/project/skillcir/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/Pter61/skillcir/blob/main/LICENSE)

**Yuanmin Tang**<sup>1</sup>, **Lin Li**<sup>2</sup>, **Yang Du**<sup>2</sup>, **Yuan Gao**<sup>2</sup>, **Massimiliano Mancini**<sup>3</sup>, **Jun Song**<sup>2</sup>, **Gaopeng Gou**<sup>1</sup>, **Gang Xiong**<sup>1\*</sup>, **Meikang Qiu**<sup>4</sup>, **YuCheng**<sup>2</sup>, **Bo Zheng**<sup>2</sup>

<sup>1</sup>Institute of Information Engineering, Chinese Academy of Sciences &nbsp;·&nbsp; <sup>2</sup>Alibaba Group &nbsp;·&nbsp; <sup>3</sup>University of Trento &nbsp;·&nbsp; <sup>4</sup>Augusta University  
<sup>\*</sup>Corresponding author

> **Official implementation** of **"SkillCIR: Intent-Guided Skill Composition for Training-Free Composed Image Retrieval"**, accepted at the **40th Conference on Neural Information Processing Systems (NeurIPS 2026)**.

<p align="center">
  <img src="https://raw.githubusercontent.com/Pter61/skillcir/main/assets/framework.png" alt="SkillCIR Framework Overview" width="100%">
</p>

---

## Highlights

- **Closing the Intent Execution Gap**: Standard training-free CIR methods use a frozen MLLM to infer user edits, but collapse heterogeneous constraints (e.g., *remove + recolor + preserve*) into a single caption similarity. **SkillCIR** routes each inferred constraint to a **typed retrieval skill** that scores gallery candidates along a dedicated evidence channel, composing per-skill scores with explicit attract/repel signs (`+` / `-`) and conditional top-*K* local verification (`PatchVerify` & `CPM`).
- **Strictly Zero-Shot Unified Skill Pool**: Induced **once offline** on 50K external pseudo-triplets (MegaPairs) via per-intent leave-one-out retrieval audit—**touching zero target-benchmark labels or validation splits**—producing a fixed pool of **6 typed skills** shared unchanged across FashionIQ, CIRCO, and CIRR.
- **Training-Free SOTA with 23.5× Lower Latency**: Improves primary metrics by **+2.8 to +7.9 points** over prior training-free SOTA (`WISER`, CVPR 2026) across 3 benchmarks and 3 OpenCLIP backbones without any parameter updates, reaching **52.51%** Avg R@10 on FashionIQ, **41.80%** mAP@5 on CIRCO, and **88.64%** R@10 on CIRR at **3.0 s/query** (**23.5× faster** than default WISER at 70.6 s/query).

<p align="center">
  <img src="https://raw.githubusercontent.com/Pter61/skillcir/main/assets/motivation.png" alt="Implicit vs Explicit Intent Execution via Typed Skills" width="96%">
</p>

## News

- **2026-12** — Presented **SkillCIR** at **NeurIPS 2026** in Sydney ([Official NeurIPS Page](https://neurips.cc/virtual/2026/poster/149869) · [OpenReview PDF](https://openreview.net/pdf?id=mabFRBx8a2)).
- **2026-11** — Released the core signed-skill-composition package of **SkillCIR**. Additional planner/verification components will be added in future updates.
- **2026-09** — **SkillCIR** is accepted to **NeurIPS 2026**!

---

## Typed Skill Pool Overview

| Skill | Sign | Target Constraint | Evidence Channel |
| :--- | :---: | :--- | :--- |
| **`TextSkill`** | `+1` | Edited target semantics *(always active)* | CLIP text–image cosine against planner target description |
| **`InstSkill`** | `+1` | Instruction-anchored literal phrasing | CLIP text–image cosine against raw modification text |
| **`GenSkill`** | `+1` | Fine-grained visual/compositional details | CLIP image–image cosine against synthesized visual hypothesis |
| **`RefSkill`** | `+1` | Reference identity & unedited attributes | CLIP cosine against reference image + preservation gloss |
| **`EntityNeg`** | `-1` | Entity / attribute removal & negation | Sign-inverted CLIP text–image cosine against removal phrase |
| **`SceneSkill`** | `±1` | Scene, layout, viewpoint & relation edits | Signed sum over required (`+1`) and forbidden (`-1`) scene phrases |

---

## Main Benchmark Results (Training-Free Zero-Shot CIR)

Results from Tables 1 & 2 of our [NeurIPS 2026 paper](https://openreview.net/pdf?id=mabFRBx8a2) across FashionIQ (`val`), CIRCO (`test`), and CIRR (`test`) with frozen OpenCLIP backbones:

| Backbone | Method | Venue | FashionIQ Avg R@10 | FashionIQ Avg R@50 | CIRCO mAP@5 | CIRCO mAP@10 | CIRCO mAP@50 | CIRR R@1 | CIRR R@5 | CIRR R@10 | CIRR R<sub>sub</sub>@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-B/32** | CIReVL | ICLR'24 | 28.29 | 49.35 | 14.94 | 15.42 | 17.82 | 23.94 | 52.51 | 66.00 | 60.17 |
| | OSrCIR | CVPR'25 | 32.34 | 53.40 | 18.04 | 19.17 | 21.85 | 25.42 | 54.54 | 68.19 | 62.31 |
| | G-MIXER | CVPR'26 | 39.62 | 59.43 | 21.33 | 22.00 | 24.98 | 35.18 | 66.19 | 76.82 | 69.98 |
| | WISER | CVPR'26 | 41.99 | 58.74 | 32.23 | 33.18 | 35.35 | 49.45 | 76.55 | 85.21 | 77.30 |
| | **SkillCIR (Ours)** | **NeurIPS'26** | **46.82** | **64.37** | **36.45** | **37.20** | **41.30** | **49.78** | **79.50** | **88.05** | **77.58** |
| **ViT-L/14** | CIReVL | ICLR'24 | 28.55 | 48.57 | 18.57 | 19.01 | 21.80 | 24.55 | 52.31 | 64.92 | 59.54 |
| | OSrCIR | CVPR'25 | 33.26 | 54.37 | 23.87 | 25.33 | 28.97 | 29.45 | 57.68 | 69.86 | 62.12 |
| | G-MIXER | CVPR'26 | 41.92 | 62.47 | 28.29 | 29.04 | 32.39 | 37.42 | 67.69 | 78.58 | 71.88 |
| | WISER | CVPR'26 | 42.17 | 58.51 | 35.10 | 36.30 | 39.15 | 49.23 | 76.72 | 85.11 | 77.81 |
| | **SkillCIR (Ours)** | **NeurIPS'26** | **48.75** | **66.67** | **40.10** | **40.95** | **46.20** | **49.61** | **80.05** | **88.55** | **78.05** |
| **ViT-G/14** | CIReVL | ICLR'24 | 32.19 | 52.36 | 26.77 | 27.59 | 31.03 | 34.65 | 64.29 | 75.06 | 67.95 |
| | OSrCIR | CVPR'25 | 37.57 | 57.11 | 30.47 | 31.14 | 36.59 | 37.26 | 67.25 | 77.33 | 69.22 |
| | G-MIXER | CVPR'26 | 39.71 | 61.98 | 31.79 | 32.54 | 36.87 | 39.18 | 69.83 | 79.35 | 72.36 |
| | WISER | CVPR'26 | 44.59 | 62.30 | 36.53 | 38.14 | 41.26 | **49.54** | 77.40 | 85.76 | **78.10** |
| | **SkillCIR (Ours)** | **NeurIPS'26** | **52.51** | **71.04** | **41.80** | **41.83** | **48.06** | 49.06 | **80.17** | **88.64** | 77.42 |

<p align="center">
  <img src="https://raw.githubusercontent.com/Pter61/skillcir/main/assets/qualitative.png" alt="Qualitative Comparison of Caption-Cosine vs SkillCIR" width="96%">
</p>

---

## Installation

From PyPI:

```bash
pip install skillcir            # core (NumPy only)
pip install 'skillcir[images]'  # optional: OpenCLIP image/text encoding
```

Or from source:

```bash
git clone https://github.com/Pter61/skillcir.git
cd skillcir
pip install -e .
```

Python 3.9+ is required.

## Quick start

Run the demo (no model download or network access needed):

```bash
python examples/run_demo.py --top-k 3 --evaluate
# or, after installation
skillcir demo --top-k 3 --evaluate --output output/demo.json
```

The demo ranks a small gallery for a "remove the seashells, keep the stingray" query and prints each candidate's total score together with the signed contribution of every active skill.

## Usage

```python
from skillcir import Gallery, QueryFeatures, retrieve

gallery = Gallery(ids, gallery_features)              # one row per image
query = QueryFeatures(target=t, reference=r, remove=n)
result = retrieve(gallery, query, active_skills=["RefSkill", "EntityNeg"], top_k=10)
for item in result.rankings:
    print(item.id, item.score, item.contributions)
```

**Pre-computed features** — put gallery and query features in a JSON manifest (see `examples/features.json` and `docs/INPUTS.md`):

```bash
skillcir rank --input examples/features.json --top-k 3 --output output/ranking.json
```

**Images with OpenCLIP**:

```bash
python examples/make_image_example.py --output output/image_example
skillcir images --input output/image_example/manifest.json \
  --model-name ViT-B-32 --pretrained laion2b_s34b_b79k \
  --device cpu --top-k 3 --output output/image_ranking.json
```

The skill plan for each query is given in the manifest; `examples/planner_prompt.txt` is a simple prompt for producing it with an MLLM. `--evaluate` reports Recall@k and mAP@k from the `relevant_ids` in the manifest.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{tang2026skillcir,
  title     = {{SkillCIR}: Intent-Guided Skill Composition for Training-Free Composed Image Retrieval},
  author    = {Tang, Yuanmin and Li, Lin and Du, Yang and Gao, Yuan and Mancini, Massimiliano and Song, Jun and Gou, Gaopeng and Xiong, Gang and Qiu, Meikang and {YuCheng} and Zheng, Bo},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=mabFRBx8a2}
}
```

## License

This project is released under the [MIT License](https://github.com/Pter61/skillcir/blob/main/LICENSE).

## Acknowledgements

Image and text encoding uses [OpenCLIP](https://github.com/mlfoundations/open_clip).
