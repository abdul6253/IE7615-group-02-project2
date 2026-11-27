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

The first command downloads only the metadata-defined test references into a git-ignored local directory. The second writes `m3_evaluation/quantitative_metrics.json` and the parameter-sensitivity plots. The reference images are not redistributed with the repository.

| Metric                           |                             Result | Generated sample                                  | Reference distribution                                                                         |
| -------------------------------- | ---------------------------------: | ------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Clean-FID (`mode=clean`)         |                            289.423 | 30 baseline images: 15 held-out prompts × 2 seeds | 200 real images from the curated Flickr30k test split; Inception-v3 feature distribution       |
| Inception Score                  | 2.469 ± 0.204 (10 splits; seed 42) | Same 30 baseline images                           | No real-image reference set; pretrained ImageNet Inception-v3 class predictions                |
| CLIP image-text similarity × 100 |           27.33 mean (M2 baseline) | 30 baseline images: 15 prompts × 2 seeds          | The corresponding 15 held-out prompt captions encoded with CLIP; not a real-image distribution |

FID was computed with `clean-fid` on CPU. It compares marginal image-feature distributions, not one-to-one generated/reference pairs. Its 200-image real reference distribution is the held-out test portion of the curated 2,000-pair Flickr30k subset, not the full Flickr30k dataset or ImageNet. The generated sample is much smaller (30 images), so treat the FID as preliminary and sample-size sensitive.

Inception Score was computed with TorchMetrics / Torch-Fidelity on CPU. It does not compare against real images; it summarizes the confidence and diversity of ImageNet-pretrained Inception predictions for generated images. With 30 images and 10 splits, there are only about three images per split, so the reported standard deviation is imprecise. CLIP measures similarity to the matching captions and provides prompt-alignment evidence, not visual-distribution distance. Its 27.33 value is the existing M2 baseline result, not a new M3 recomputation. Exact M3 FID and IS counts and settings are in `m3_evaluation/quantitative_metrics.json`.

### 3.1 Existing Milestone 2 evidence

- Baseline mean CLIP: 27.33 across 30 baseline samples.
- Guidance: 20.78 at scale 1, rising to 25.97 at scale 7.5, then remaining near 25.6–25.9 through scale 15.
- Sampler / steps: DPM-Solver++ reached 3.75 s/image at 20 steps; PNDM reached 5.65 s at 30 steps.
- Schedule: DDIM linear achieved 25.97 mean CLIP and 54.4 saturation; scaled-linear achieved 25.82 and 41.7 saturation.
- LoRA: U-Net training uses 1.6M trainable parameters out of 861M and 800 steps; final prompt-conditioning comparison remains to be reported with held-out outputs.

## 4. Parameter-sensitivity analysis

This analysis uses the existing saved 202-image sweep, generated on a Tesla T4 in 20.9 minutes; it reanalyzes those outputs rather than claiming a new GPU generation run. Four generation dimensions were varied:

| Dimension                | Settings                                                     |                             Samples |
| ------------------------ | ------------------------------------------------------------ | ----------------------------------: |
| Classifier-free guidance | 1, 3, 5, 7.5, 10, 15                                         | 72 (4 prompts × 6 scales × 3 seeds) |
| Sampler                  | DDPM, DDIM, PNDM, Euler, DPM-Solver++                        |              80, crossed with steps |
| Denoising steps          | 10, 20, 30, 50                                               |           80, crossed with samplers |
| Noise / sigma schedule   | DDIM scaled-linear, linear, cosine; DPM++ default and Karras |        20 (4 prompts × 5 schedules) |

The remaining 30 images are the baseline reference (15 prompts × 2 seeds). The sampler and step dimensions form a 5 × 4 grid over the same four prompts. The embedding choice was not varied in this 202-image sweep. A separate M2 comparison reported CLIP / raw BERT / BERT-adapter CLIP scores of 28.8 / 9.9 / 21.4 in its own setup; those values are contextual and not a matched factor in the plots below.

### Trade-offs and results

- **Guidance, alignment, and variety:** mean prompt CLIP rises from 20.78 at guidance 1 to 25.97 at 7.5, then stays near 25.6–25.9 through 15. Meanwhile, mean inter-seed CLIP similarity rises from 68.24 to 89.64 (higher means less variety), and saturation rises from 30.68 to 57.51. Guidance 7.5 is a practical balance in this sweep; stronger guidance adds little alignment while reducing variety and increasing saturation.
- **Sampler, steps, and compute:** DPM-Solver++ at 20 steps records 3.75 s/image and CLIP 25.86; PNDM at 30 steps records 5.65 s/image and CLIP 26.84. The former is about 34% faster with a 0.98-point lower CLIP score. Scores do not improve monotonically with more steps: for example, DDPM scores 27.38 at 10 steps and 25.95 at 50, while runtime increases from 1.98 to 8.91 seconds.
- **Noise schedule:** DDIM linear scores 25.97 CLIP versus 25.82 for the trained scaled-linear schedule, but saturation is higher (54.4 vs. 41.7) and runtime is slightly longer (5.74 vs. 5.53 s/image). DPM++ default sigmas score 25.86 at 3.65 s/image versus 25.62 at 3.73 s/image with Karras sigmas.

CLIP is an alignment proxy, not a complete image-quality measure; saturation and seed similarity are separate diagnostics. These are small, prompt-limited sweeps, so differences should be treated as descriptive rather than statistically conclusive.

Generated figures: [alignment vs. variety](../m3_evaluation/alignment_diversity_tradeoff.png), [alignment vs. compute](../m3_evaluation/quality_compute_tradeoff.png), [guidance](../m3_evaluation/guidance_sensitivity.png), [sampler and steps](../m3_evaluation/sampler_sensitivity.png), and [schedule](../m3_evaluation/schedule_sensitivity.png). Full values are in `m3_evaluation/parameter_sensitivity.json`.

## 5. Qualitative prompt-to-image alignment

The curated review in `docs/m3_qualitative_alignment.md` samples strong scene matches and failures from the 15-prompt, two-seed baseline. In this deliberately selected subset, focal-subject/action prompts average 28.89 CLIP versus 24.89 for action/count/role-heavy prompts; these are descriptive means from three prompts per group, not a statistical comparison. Across failures, salient objects and settings tend to survive while exact actions, counts, and relations drift. A rave sample retains a high CLIP score despite severe oversaturation, showing why CLIP needs visual-quality review. This is a single-reviewer screening, not an independent panel; teammate scoring remains outstanding. Supplement CLIP with explicit error categories:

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
