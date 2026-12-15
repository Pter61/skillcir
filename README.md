# [NeurIPS 2026] SkillCIR: Intent-Guided Skill Composition for Training-Free Composed Image Retrieval

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS%202026-Accepted-7c3aed)](https://neurips.cc/virtual/2026/poster/149869)
[![OpenReview](https://img.shields.io/badge/OpenReview-mabFRBx8a2-8c1b13)](https://openreview.net/forum?id=mabFRBx8a2)
[![NeurIPS Poster](https://img.shields.io/badge/NeurIPS%202026-Official%20Page-2563eb)](https://neurips.cc/virtual/2026/poster/149869)
[![PyPI](https://img.shields.io/pypi/v/skillcir)](https://pypi.org/project/skillcir/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/Pter61/skillcir/blob/main/LICENSE)

**Yuanmin Tang**<sup>1</sup>, **Lin Li**<sup>2</sup>, **Yang Du**<sup>2</sup>, **Yuan Gao**<sup>2</sup>, **Massimiliano Mancini**<sup>3</sup>, **Jun Song**<sup>2</sup>, **Gaopeng Gou**<sup>1</sup>, **Gang Xiong**<sup>1</sup>, **Meikang Qiu**<sup>4</sup>, **YuCheng**<sup>2</sup>, **Bo Zheng**<sup>2</sup>

<sup>1</sup>Institute of Information Engineering, Chinese Academy of Sciences &nbsp;·&nbsp; <sup>2</sup>Alibaba Group &nbsp;·&nbsp; <sup>3</sup>University of Trento &nbsp;·&nbsp; <sup>4</sup>Augusta University

> **Official implementation** of **"SkillCIR: Intent-Guided Skill Composition for Training-Free Composed Image Retrieval"**, accepted at the **40th Conference on Neural Information Processing Systems (NeurIPS 2026)**.

Training-free composed image retrieval (CIR) methods use a frozen MLLM to reason about the user's edit, but then compress every inferred constraint into a single retrieval signal. **SkillCIR** tackles this *intent execution gap* instead: each inferred constraint activates a typed retrieval skill that scores gallery candidates along one evidence channel, and the per-skill scores are composed in score space with explicit signs and local verification at ranking time.

## News

- **2026-12** — Presented **SkillCIR** at **NeurIPS 2026** in Sydney ([Official NeurIPS 2026 Page](https://neurips.cc/virtual/2026/poster/149869)).
- **2026-11** — We release a basic version of the SkillCIR code. More components will be added in future updates.
- **2026-09** — **SkillCIR** is accepted to **NeurIPS 2026**!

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

This project is released under the [MIT License](LICENSE).

## Acknowledgements

Image and text encoding uses [OpenCLIP](https://github.com/mlfoundations/open_clip).
