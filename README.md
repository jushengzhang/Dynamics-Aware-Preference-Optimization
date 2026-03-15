# Dynamics-Aware Preference Optimization for Vision-Language Models

Official implementation of **Dynamics-Aware Preference Optimization for Vision-Language Models (CVPR 2026)**. This repository contains a compact reference implementation of a two-stage alignment recipe:

- **Stage 1: Smooth SFT** with gentle negatives
- **Stage 2: Cooling-Weighted DPO (CW-DPO)** for stable preference optimization

> Current release includes cleaned reference training scripts and paper figures for easier reproduction and inspection.

## Overview

Modern VLM preference tuning can become unstable when negative samples are too easy, off-distribution, or uninformative. This repository organizes a simple two-stage solution:

1. **Smooth SFT** regularizes the policy with soft negative supervision.
2. **CW-DPO** downweights uninformative negatives using a cooling weight derived from the model's learning dynamics.

## Method Figures

### Method overview

![CW-DPO overview](assets/cw_dpo_overview.png)

### Smooth SFT and CW-DPO intuition

![Smooth SFT and CW-DPO](assets/smooth_sft_and_cw_dpo.png)

## Repository Structure

```text
.
├── README.md
├── CITATION.cff
├── .gitignore
├── .env.example
├── assets/
│   ├── cw_dpo_overview.png
│   └── smooth_sft_and_cw_dpo.png
├── train_SFT_now.py      # Stage 1: Smooth SFT / constrained SFT
└── train_DPO_now.py      # Stage 2: Cooling-Weighted DPO
```

## Installation

### Recommended environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch transformers accelerate peft qwen-vl-utils tqdm
```

## Data Format

Both training scripts expect a JSON file containing a list of samples. Each sample should include a `conversations` field with at least the following turns:

- one `user` turn containing image markup with `<|vision_start|> ... <|vision_end|>`
- one `assistant` turn containing the preferred response
- one `gentle_negative` turn containing the soft negative response

A simplified example:

```json
[
  {
    "conversations": [
      {
        "from": "user",
        "value": "<|vision_start|>images/example.jpg<|vision_end|> Describe the image."
      },
      {
        "from": "assistant",
        "value": "A child runs along a park path in a blue sweater."
      },
      {
        "from": "gentle_negative",
        "value": "A child runs along a park path in a red sweater."
      }
    ]
  }
]
```

## Stage 1: Smooth SFT

Run Stage 1 with constrained smoothing on gentle negatives:

```bash
python train_SFT_now.py \
  --pretrained_model Qwen/Qwen2.5-VL-72B-Instruct \
  --gentle_json /path/to/data.json \
  --img_root /path/to/images \
  --output_dir ./outputs/sft_c
```

Key defaults in the current script:

- learning rate: `1e-5`
- stage-1 split ratio: `0.75`
- split seed: `123`
- max sequence length: `2048`
- frozen vision tower
- LoRA rank: `64`
- LoRA alpha: `128`
- LoRA dropout: `0.05`
- constraint parameter `C`: `4.0`
- constraint weight `lambda`: `0.1`

## Stage 2: CW-DPO

Run Stage 2 with cooling-weighted preference optimization:

```bash
python train_DPO_now.py \
  --pretrained_model Qwen/Qwen2.5-VL-72B-Instruct \
  --ref_model ./outputs/sft_c \
  --gentle_json /path/to/data.json \
  --img_root /path/to/images \
  --output_dir ./outputs/cw_dpo
```

Key defaults in the current script:

- learning rate: `5e-6`
- `beta`: `0.1`
- cooling floor log-probability: `-3.0`
- cooling temperature `tau`: `1.0`
- stage-1 split ratio: `0.75`
- split seed: `123`

## Training Notes

- These scripts are intended as a **clean and readable reference implementation**.
- Large-scale runs may require distributed training, gradient checkpointing, or ZeRO/DeepSpeed adaptation.
- For strict reproducibility, you should additionally publish:
  - exact dependency versions
  - full data construction details for `gentle_negative`
  - full hyperparameter logs and checkpoint metadata

## Planned Releases

- training configs for multiple VLM backbones
- reproducible launch scripts
- evaluation scripts and reporting templates
- additional dataset construction details

## Citation

```bibtex
@inproceedings{zhang2026dynamicsaware,
  title={Dynamics-Aware Preference Optimization for Vision-Language Models},
  author={Jusheng Zhang and collaborators},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

## License

No license file is included in this release package yet. Add an explicit license before public open-source release.

## Contact

For questions about the code release, please open an issue or contact the repository maintainers.
