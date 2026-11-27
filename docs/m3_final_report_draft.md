# Project 2 — Milestone 3 Final Report Draft

**Team:** Abdellah Faleh, Jin-Woo Hong, Samuel Tong, Tristan Lyons<br>
**Project:** Text-to-Image Generation Using Transformer and Diffusion Models

## 1. Executive summary

This report summarizes the final quantitative and qualitative evaluation of Stable Diffusion 1.5 on Flickr30k prompts. The evaluation combines distribution-level image metrics, prompt-alignment scores, parameter sensitivity, and human-readable visual review.

## 2. Evaluation setup

- Dataset: 2,000 cleaned Flickr30k pairs; 200 test pairs for held-out evaluation.
- Baseline model: `stable-diffusion-v1-5/stable-diffusion-v1-5`.
- Text encoder: CLIP ViT-L/14.
- Base settings: PNDM, 30 steps, guidance scale 7.5, 512×512, fixed seeds.
- Quantitative metrics:
  - FID between held-out real test images and generated test-prompt images (lower is better).
  - Inception Score on generated images (higher is better, with standard deviation across splits).
  - CLIP cosine similarity × 100 (higher indicates stronger prompt alignment).
- Held-out rule: select and report only test-split prompts; do not tune on test images.

## 3. Quantitative results

Run:

```powershell
python scripts/prepare_m3_fid_images.py
python scripts/evaluate_m3_metrics.py --real-images data/flickr30k_subset/fid_test_images
```

The first command downloads only the metadata-defined test references into a git-ignored local directory. The second writes `m3_evaluation/quantitative_metrics.json` and the three parameter-sensitivity plots. The reference images are not redistributed with the repository.

### 3.1 Held-out FID

| Metric                   |  Result | Evaluation set                                |
| ------------------------ | ------: | --------------------------------------------- |
| Clean-FID (`mode=clean`) | 289.423 | 200 real test images, 30 baseline generations |

Computed on CPU with `clean-fid`. The generated set contains 15 held-out prompts × 2 seeds, while the reference set contains all 200 test images. Treat this as preliminary: FID is sensitive to sample count, and the generated set is small relative to the reference set. The exact counts, mode, and device are recorded in `m3_evaluation/quantitative_metrics.json`.

### 3.2 Inception Score

| Metric          |                             Result | Evaluation set                                         |
| --------------- | ---------------------------------: | ------------------------------------------------------ |
| Inception Score | 2.469 ± 0.204 (10 splits; seed 42) | 30 baseline generations, 15 held-out prompts × 2 seeds |

Computed with TorchMetrics / Torch-Fidelity on CPU using split seed 42. Treat this as a preliminary score: 30 images is a small sample, and Inception Score measures image-class diversity/confidence rather than prompt alignment. The machine-readable result is in `m3_evaluation/quantitative_metrics.json`.

### 3.3 Existing Milestone 2 evidence

- Baseline mean CLIP: 27.33 across 30 baseline samples.
- Guidance: 20.78 at scale 1, rising to 25.97 at scale 7.5, then remaining near 25.6–25.9 through scale 15.
- Sampler / steps: DPM-Solver++ reached 3.75 s/image at 20 steps; PNDM reached 5.65 s at 30 steps.
- Schedule: DDIM linear achieved 25.97 mean CLIP and 54.4 saturation; scaled-linear achieved 25.82 and 41.7 saturation.
- LoRA: U-Net training uses 1.6M trainable parameters out of 861M and 800 steps; final prompt-conditioning comparison remains to be reported with held-out outputs.

## 4. Parameter-sensitivity analysis

The first three experimental dimensions are:

1. **Classifier-free guidance scale:** scales 1, 3, 5, 7.5, 10, and 15.
2. **Sampler and denoising steps:** DDPM, DDIM, PNDM, Euler, and DPM-Solver++ at 10, 20, 30, and 50 steps.
3. **Noise schedule or sigma schedule:** DDIM scaled-linear, linear, and cosine; DPM-Solver++ default and Karras sigmas.

The existing 202-image sweep supplies results across all three dimensions. In the baseline subset, guidance-scale CLIP rises from 20.78 at scale 1 to 25.97 at 7.5 and then stays nearly flat through 15, while saturation rises from 30.68 to 57.51. This supports 7.5 as a practical tradeoff, not a universal optimum.

At 20 steps, DPM-Solver++ takes 3.75 s/image with mean CLIP 25.86; the 30-step PNDM baseline takes 5.65 s/image with CLIP 26.84. For schedules, DDIM linear has the highest tested CLIP (25.97) but also higher saturation (54.4) than the trained scaled-linear schedule (CLIP 25.82, saturation 41.7). The small CLIP differences should be treated cautiously because the sweeps use a limited prompt set.

Generated figures: [guidance](../m3_evaluation/guidance_sensitivity.png), [sampler and steps](../m3_evaluation/sampler_sensitivity.png), and [schedule](../m3_evaluation/schedule_sensitivity.png). Full values are in `m3_evaluation/parameter_sensitivity.json`.

## 5. Qualitative prompt-to-image alignment

The initial visual screen of the 15-prompt, two-seed baseline is recorded in `docs/m3_qualitative_alignment.md` and illustrated in `m2_generation/A_baseline_gallery.png`. It finds reliable broad-scene recognition but recurring count, attribute, and relation errors. This is a single-pass draft observation, not an independent multi-reviewer score; teammate scoring remains outstanding. Supplement CLIP with explicit error categories:

- missing or extra objects;
- wrong number of people or animals;
- incorrect clothing or color;
- incorrect action or pose;
- broken spatial relationship;
- facial or hand distortion;
- incoherent background or composition.

CLIP scores may indicate semantic similarity but do not verify exact counts, relations, or visual realism.

## 6. Recommendations

**Draft recommendation:** retain guidance scale 7.5 as the alignment/diversity baseline. DPM-Solver++ at 20 steps is a strong efficiency candidate. Schedule comparison should prefer the setting with lower saturation and equal or better CLIP rather than CLIP alone.

## 7. Limitations

- FID is unstable with only 30 generated images; for a stronger estimate, generate baseline outputs for all 200 held-out test captions and rerun against the same 200 references.
- Inception Score measures generated quality/diversity rather than prompt adherence.
- CLIP can reward text-like visual patterns and may miss exact object counts or spatial relations.
- Flickr30k real images are omitted from GitHub for licensing reasons, so FID and any full dataset regeneration require rebuilding or unzipping the local held-out image set.

## 8. Reproducibility checklist

- [x] Real test-image directory restored and FID computed.
- [ ] Same seeds used across compared settings.
- [ ] Same held-out prompts used across metric calculations.
- [x] Generated and real image counts recorded.
- [x] FID implementation and mode recorded.
- [x] IS implementation, splits, and device recorded.
- [ ] Qualitative review independently scored by at least two team members.
- [ ] Final output tables and plots linked in this report.
