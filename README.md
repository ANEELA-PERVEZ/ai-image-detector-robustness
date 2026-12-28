# Do public AI-image detectors survive social media?

Code, per-image predictions and figures for a study of public, pretrained AI-image detectors on recent (2024–2026) generators, on images recompressed the way messaging apps and social networks do, and on synthetic chest X-rays.

Author: Aneela Pervez · ORCID [0009-0000-3914-5336](https://orcid.org/0009-0000-3914-5336)

## Main results

| Finding | Number |
|---|---|
| Fakes caught by the strongest detector (SwinV2, `haywoodsloan/ai-image-detector-deploy`) on original files, 1,595 images | 71.7% [68.5–74.9] |
| Same detector after three WhatsApp-style reshares | 49.3% [45.7–52.9] |
| Same detector: fakes from 2026 vs pre-2024 generators (original files) | 65% vs 93% |
| Reshared images: fakes caught with a threshold calibrated on held-out data | 56.7% → 64.3% (real images still 98.5% correct) |
| Best balanced accuracy on synthetic vs real chest X-rays (natural-photo detectors, no retraining) | 66% |
| Study 7: AUC of the SwinV2 detector before → after compression-aware fine-tuning (three reshares; real Reddit posts) | 0.897 → 0.931; 0.897 → 0.936 |
| Study 7: fakes caught after three reshares when 99% of real images pass (released vs fine-tuned) | 64% vs 56% (difference not significant) |

Brackets are 95% bootstrap intervals. See `results/` for every table.

## What is in this repository

| Folder | Contents |
|---|---|
| `code/` | One script per study (`nb1`–`nb7`), `make_figs.py` for the charts and `s7_fixed_false_alarm.py` for the study 7 fixed false-alarm analysis |
| `results/` | The summary table each study produced |
| `predictions/` | Per-image detector scores (no images, no prompts): dataset index, label, generator, release date and one score per detector and condition |
| `figures/` | Charts used in the paper |

## Studies

1. Scale-up: two strongest detectors, 1,595 images, 63 generators, three conditions, bootstrap intervals, release-year analysis.
2. Seven public detectors on the same 500 images.
3. Social-media conditions (WhatsApp-, Facebook-, Instagram-like, screenshot, crop, downscale, three reshares).
4. and 4b. Medical transfer: real vs synthetic chest X-rays, with a linear-probe check for source shortcuts.
5. Low-cost fixes: threshold calibration, test-time recompression, a small head on frozen features.
6. Occlusion evidence maps before and after resharing.
7. Compression-aware fine-tuning of the SwinV2 detector (consistency loss), tested on the 500-image set, on in-the-wild Reddit images and on chest X-rays. AUC rose on every everyday-image set, but fakes caught at a fixed false-alarm rate did not.

## Reproduce

Each script runs as one cell on a free Kaggle or Colab notebook (internet on; a T4 GPU helps but CPU works). Outputs go to `/kaggle/working/studyN/` or `/content/studyN/`.

## Data and models

- Images: [ComplexDataLab/OpenFakeTiny](https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny) (core and reddit configurations); see OpenFake, Livernoche et al. (2025), [arXiv:2509.09495](https://arxiv.org/abs/2509.09495).
- Chest X-rays: [hf-vision/chest-xray-pneumonia](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) and [chimbiwide/synthetic-chest-xray-pneumonia](https://huggingface.co/datasets/chimbiwide/synthetic-chest-xray-pneumonia).
- Detectors are public Hugging Face models used as released (studies 1–6). Study 7 fine-tunes `haywoodsloan/ai-image-detector-deploy` (Apache-2.0).

No images from any dataset are redistributed here.

## Honesty notes

- Studies 1–6 apply and evaluate public pretrained detectors; they do not train them. The only training is a small logistic head on frozen features (studies 4/4b/5) and the fine-tuning in study 7.
- Compression is simulated with JPEG settings typical of each platform; the Reddit test in study 7 adds real, unknown platform processing.
- The medical linear probe separates the two X-ray sources almost perfectly, but this most likely reflects dataset fingerprints, not generation traces. A second synthetic source is needed.

## AI assistance

An AI assistant (Claude, Anthropic) helped write and run the analysis code and draft and edit the text. The author defined the research questions, approved each experiment and takes full responsibility for the content.

## Citation

Pervez, A. (2026). Do Public AI-Image Detectors Still Work After Images Are Shared? A Study of Compression, New Generators and Chest X-rays. Preprint, Zenodo. https://doi.org/10.5281/zenodo.25705134

Related work by the author: Pervez, A. (2026). A Modular Heuristic Framework for Multimodal Synthetic Media Analysis. Zenodo (v2). https://doi.org/10.5281/zenodo.21841250

## License

Code: MIT. Predictions and figures: CC BY 4.0.
