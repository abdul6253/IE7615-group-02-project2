from pathlib import Path
import json
import csv

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
    Image,
    KeepTogether,
)


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "Project2_M4_Final_Report.pdf"
FIG = DOCS / "m4_report_figures"
FIG.mkdir(parents=True, exist_ok=True)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="TitleCenter",
    parent=styles["Title"],
    alignment=TA_CENTER,
    fontSize=22,
    leading=26,
    spaceAfter=16,
))
styles.add(ParagraphStyle(
    name="Subtitle",
    parent=styles["Normal"],
    alignment=TA_CENTER,
    fontSize=11,
    leading=15,
    textColor=colors.HexColor("#444444"),
    spaceAfter=10,
))
styles.add(ParagraphStyle(
    name="H1Custom",
    parent=styles["Heading1"],
    fontSize=15,
    leading=18,
    textColor=colors.HexColor("#1F4E79"),
    spaceBefore=4,
    spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="H2Custom",
    parent=styles["Heading2"],
    fontSize=11,
    leading=13,
    textColor=colors.HexColor("#2F5597"),
    spaceBefore=5,
    spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="BodyCustom",
    parent=styles["BodyText"],
    fontSize=9.2,
    leading=12.2,
    alignment=0,
    spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="Small",
    parent=styles["BodyText"],
    fontSize=7.8,
    leading=9.8,
))


def table(data, widths, header=True, font=7.5):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmds = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("LEADING", (0, 0), (-1, -1), font + 2),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#9EADBA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E7F5")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    t.setStyle(TableStyle(cmds))
    return t


def make_guidance_plot():
    summary = json.loads((ROOT / "m2_generation" / "summary.json").read_text())
    guidance = summary["B_guidance"]
    gs = [x["guidance"] for x in guidance]
    clips = [x["clip_score"] for x in guidance]
    saturations = [x["saturation"] for x in guidance]

    fig, ax1 = plt.subplots(figsize=(7.4, 3.1))
    ax1.plot(gs, clips, marker="o", linewidth=2, color="#1F4E79", label="CLIP score")
    ax1.set_xlabel("Classifier-free guidance scale")
    ax1.set_ylabel("Mean CLIP score")
    ax1.set_xticks(gs)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(gs, saturations, marker="s", linewidth=2, color="#C55A11", label="Saturation")
    ax2.set_ylabel("Saturation")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)
    fig.tight_layout()
    path = FIG / "guidance_tradeoff.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def make_sampler_plot():
    summary = json.loads((ROOT / "m2_generation" / "summary.json").read_text())
    conv = {}
    with (ROOT / "m2_generation" / "sampler_convergence_diff_to_50.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            conv[row["sampler"]] = [float(row["10"]), float(row["20"]), float(row["30"]), float(row["50"])]

    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    for name, values in conv.items():
        ax.plot([10, 20, 30, 50], values, marker="o", linewidth=1.8, label=name)
    ax.set_xlabel("Sampling steps")
    ax.set_ylabel("Mean difference vs. 50-step output")
    ax.set_xticks([10, 20, 30, 50])
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=7, frameon=False)
    fig.tight_layout()
    path = FIG / "sampler_convergence.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


guidance_plot = make_guidance_plot()
sampler_plot = make_sampler_plot()

doc = SimpleDocTemplate(
    str(OUT),
    pagesize=letter,
    rightMargin=0.55 * inch,
    leftMargin=0.55 * inch,
    topMargin=0.52 * inch,
    bottomMargin=0.52 * inch,
    title="Project 2 - Final Report",
    author="IE 7615 Group 02",
)

story = []

# Page 1
story.append(Spacer(1, 0.7 * inch))
story.append(Paragraph("Text-to-Image Generation Using Transformer and Diffusion Models", styles["TitleCenter"]))
story.append(Paragraph(
    "Final Report — Milestone 4 | IE 7615 Deep Learning for AI | Group 02",
    styles["Subtitle"],
))
story.append(Spacer(1, 0.12 * inch))
story.append(Paragraph(
    "<b>Team:</b> Abdellah Faleh, Jin-Woo Hong, Samuel Tong, and Tristan Lyons",
    styles["Subtitle"],
))
story.append(Paragraph(
    "<b>Executive summary.</b> We implement a 512×512 text-to-image pipeline that combines "
    "CLIP ViT-L/14 text conditioning with Stable Diffusion 1.5. On a curated Flickr30k subset "
    "(2,000 pairs; 1,600 train / 200 validation / 200 test), text is encoded into token-level "
    "CLIP embeddings and used at every U-Net cross-attention step. The pipeline reproduces the "
    "reference generation loop exactly, supports parameter sweeps, and investigates a 17-million "
    "parameter BERT-to-CLIP adapter and rank-8 U-Net LoRA fine-tuning.",
    styles["BodyCustom"],
))
story.append(Paragraph(
    "<b>Principal findings.</b> Correct caption conditioning is strong: 6 of 6 test captions "
    "retrieved the matching generated image as best, compared with a 7.82 mean mismatched-caption "
    "score. Guidance improves alignment rapidly before saturating near 7.5–10.0. Samplers diverge "
    "from 50-step references, with DPM-Solver++ and Euler providing fast 20-step alternatives. "
    "A baseline FID of 290.16 against 200 real Flickr30k test images and an Inception Score of "
    "2.471 ± 0.186 for 30 generations are included as Milestone 3 distribution measures.",
    styles["BodyCustom"],
))
story.append(Paragraph(
    "<b>Scope and limitations.</b> FID and Inception Score are distribution-level indicators, "
    "not proof of prompt correctness or human preference. FID here uses only 30 generated baseline "
    "images against 200 real images, so absolute FID should be interpreted cautiously.",
    styles["BodyCustom"],
))
story.append(PageBreak())

# Page 2
story.append(Paragraph("1. Introduction and Motivation", styles["H1Custom"]))
story.append(Paragraph(
    "Generative image systems translate natural-language descriptions into photorealistic or "
    "stylized pixels. For this project, the central technical question is not merely whether a "
    "diffusion model can generate an image, but whether the complete conditioning path—text "
    "tokenization, semantic encoding, cross-attention, denoising, and latent decoding—remains "
    "measurable and controllable. Flickr30k offers a useful testbed because each image is paired "
    "with multiple human captions and a broad set of everyday scenes.",
    styles["BodyCustom"],
))
story.append(Paragraph(
    "The project has four motivations: (1) reproduce a pretrained text-to-image system rather "
    "than treating it as a black box; (2) quantify the effect of guidance, sampler, step count, "
    "noise schedule, text encoder, and LoRA adaptation; (3) separate prompt alignment from visual "
    "divergence and computational cost; and (4) treat the resulting system's risks—consent, "
    "copyright, representation, environmental cost, and impersonation—as part of the engineering "
    "specification, not as an appendix.",
    styles["BodyCustom"],
))
story.append(Paragraph("1.1 Research Questions", styles["H2Custom"]))
story.append(Paragraph(
    "<b>RQ1:</b> Does token-level CLIP conditioning materially control Stable Diffusion output? "
    "<b>RQ2:</b> Which guidance scale offers the best alignment–diversity–saturation trade-off? "
    "<b>RQ3:</b> Which sampling configuration provides the best quality–latency trade-off? "
    "<b>RQ4:</b> Can alternative text encoders be adapted at modest cost, and does LoRA fine-tuning "
    "change behavior without retraining the full U-Net?",
    styles["BodyCustom"],
))
story.append(Paragraph("2. Background and Related Work", styles["H1Custom"]))
story.append(Paragraph(
    "Diffusion models learn to reverse a progressive noising process. DDPM [1] establishes "
    "discrete denoising training and sampling; DDIM [2] enables substantially faster deterministic "
    "sampling; latent diffusion [3] performs the process in a VAE latent space to reduce compute "
    "while preserving image-level quality. Stable Diffusion combines a CLIP text encoder with a "
    "latent U-Net and classifier-free guidance, while LoRA [4] adapts attention projections using "
    "low-rank trainable matrices.",
    styles["BodyCustom"],
))
story.append(Paragraph(
    "CLIP [5] learns a shared image–text representation from noisy web supervision. It is effective "
    "for retrieval and zero-shot evaluation, but image–text contrastive similarity is an imperfect "
    "proxy for factual detail, spatial relations, and human aesthetics. FID [6] estimates distribution "
    "distance in Inception feature space; lower is better. Inception Score [7] rewards class confidence "
    "and diversity but does not compare against real distributions and is weak as a standalone prompt "
    "adherence metric.",
    styles["BodyCustom"],
))
story.append(PageBreak())

# Page 3
story.append(Paragraph("3. Methodology and Model Architecture", styles["H1Custom"]))
architecture = [
    ["Stage", "Input", "Representation", "Role"],
    ["Tokenizer", "Caption", "77 CLIP token IDs", "Fixed sequence, start/end tokens"],
    ["CLIP text encoder", "Token IDs", "77 × 768 hidden states", "Cross-attention keys and values"],
    ["U-Net", "Latent + timestep + text", "4 × 64 × 64 latent", "Predict residual noise/velocity"],
    ["Guidance", "Conditional + empty prompt", "2 × 77 × 768", "Classifier-free interpolation"],
    ["VAE decoder", "Final latent", "3 × 512 × 512", "Pixel-level RGB output"],
]
story.append(table(architecture, [1.05*inch, 1.35*inch, 1.55*inch, 2.55*inch], font=7.3))
story.append(Spacer(1, 8))
story.append(Paragraph(
    "The generation step starts from Gaussian noise seeded at prompt-specific values. The U-Net "
    "uses the same initial latent, timestep schedule, and guidance equation across comparisons. "
    "At guidance scale <i>w</i>, the predicted noise is extrapolated from empty-prompt and "
    "caption-conditioned predictions. The VAE then scales and decodes the denoised latent.",
    styles["BodyCustom"],
))
story.append(Paragraph("3.1 Dataset and Conditioning", styles["H2Custom"]))
story.append(Paragraph(
    "Flickr30k was reconstructed into 2,000 paired records, with 1,600 train, 200 validation, "
    "and 200 test. Images were standardized to 512×512 and captions cleaned. Original Flickr30k "
    "images were not committed because of licensing restrictions. The 15-caption test set was "
    "shared across baseline and parameter sweeps, and seed 42 was used for the fixed baseline.",
    styles["BodyCustom"],
))
story.append(Paragraph("3.2 Adapter and LoRA Experiments", styles["H2Custom"]))
story.append(Paragraph(
    "A 17-million-parameter BERT-to-CLIP adapter maps raw BERT representations toward CLIP "
    "compatibility, enabling a controlled encoder comparison. It was trained for 15 epochs on "
    "7,613 training captions with batch size 64 and learning rate 3×10⁻⁴. Separately, rank-8 LoRA "
    "matrices were added to U-Net query, key, value, and output projections (<i>to_q</i>, "
    "<i>to_k</i>, <i>to_v</i>, <i>to_out.0</i>). Only 1.6 million of 861 million U-Net parameters "
    "were trainable; 800 updates used batch size 1 and learning rate 10⁻⁴.",
    styles["BodyCustom"],
))
story.append(Paragraph("3.3 Evaluation Protocol", styles["H2Custom"]))
story.append(Paragraph(
    "CLIP alignment, saturation, seed similarity, 50-step reference difference, generation time, "
    "and GPU memory are measured under fixed seeds. FID uses 30 baseline generations and 200 real "
    "test images with the standard pytorch-fid Inception-v3 activations. Inception Score uses the "
    "same 30 generated baseline images. These outputs complement human review of missing objects, "
    "distorted anatomy, incorrect relations, and composition.",
    styles["BodyCustom"],
))
story.append(PageBreak())

# Page 4
story.append(Paragraph("4. Experimental Setup and Results", styles["H1Custom"]))
story.append(Paragraph(
    "<b>Hardware and environment.</b> Experiments ran on a Google Colab NVIDIA Tesla T4 (CUDA "
    "environment), Python 3.13.16, PyTorch 2.11.0+cu130, Diffusers 0.42.1, and Transformers 5.22.0.",
    styles["BodyCustom"],
))
setup = [
    ["Component / setting", "Value"],
    ["Dataset", "Flickr30k, 2,000 pairs: 1,600 / 200 / 200"],
    ["Text encoder", "openai/clip-vit-large-patch14"],
    ["Diffusion backbone", "stable-diffusion-v1-5/stable-diffusion-v1-5"],
    ["Image resolution", "512 × 512"],
    ["Fixed baseline", "PNDM, 30 steps, guidance 7.5, seed 42"],
    ["Guidance sweep", "1, 3, 5, 7.5, 10, 15"],
    ["Sampler sweep", "DDPM, DDIM, PNDM, Euler, DPM-Solver++; 10–50 steps"],
]
story.append(table(setup, [2.05*inch, 4.45*inch], font=7.8))
story.append(Spacer(1, 8))
story.append(Paragraph("4.1 Primary Milestone 3 Metrics", styles["H2Custom"]))
metrics = [
    ["Metric", "Sample", "Result", "Interpretation"],
    ["CLIP baseline", "30 images / 15 prompts", "27.33", "Prompt-alignment indicator"],
    ["FID", "30 generated vs. 200 real", "290.16", "Large small-sample FID; lower is better"],
    ["Inception Score", "30 generated", "2.471 ± 0.186", "Moderate quality/diversity proxy"],
    ["Denoising reproduction", "Same prompt and seed", "0.0 mean pixel difference", "Matches reference pipeline"],
    ["Caption control", "6 test prompts", "6/6 own caption best", "Strong text conditioning"],
]
story.append(table(metrics, [1.25*inch, 1.55*inch, 1.45*inch, 2.25*inch], font=7.3))
story.append(Spacer(1, 8))
story.append(Paragraph("4.2 Adapter and Fine-Tuning Results", styles["H2Custom"]))
adapter = [
    ["Model / run", "Mean CLIP", "Efficiency or fit"],
    ["CLIP text encoder", "28.78", "Reference encoder"],
    ["Raw BERT", "9.88", "Poor native compatibility"],
    ["BERT + adapter", "21.40", "Improves +11.52 points"],
    ["LoRA", "Not yet held out", "Loss 0.10–0.24; no clear convergence trend"],
]
story.append(table(adapter, [1.75*inch, 1.25*inch, 3.5*inch], font=7.8))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "The adapter best validation loss was 0.5166 at epoch 12, versus 1.0046 for an average-only "
    "baseline. Validation token cosine reached 0.7847. LoRA reduced no robust held-out comparison "
    "is available in the repository, so its loss trace is reported as training evidence rather than "
    "an unqualified quality claim.",
    styles["Small"],
))
story.append(PageBreak())

# Page 5
story.append(Paragraph("5. Parameter Sensitivity and Model Comparison", styles["H1Custom"]))
story.append(Image(str(guidance_plot), width=6.9*inch, height=2.9*inch))
story.append(Paragraph(
    "<b>Guidance.</b> Mean CLIP rises from 20.78 at scale 1 to 24.83 at 3 and 25.97 at 7.5. "
    "At 10–15, alignment remains 25.64–25.87 while saturation increases 50.77–57.51 and seed "
    "similarity increases 87.30–89.64. Thus guidance 7.5 is a sensible alignment–appearance "
    "balance, while scale 15 is more deterministic and more likely to clip.",
    styles["Small"],
))
story.append(Spacer(1, 5))
story.append(Image(str(sampler_plot), width=6.9*inch, height=2.9*inch))
story.append(Paragraph(
    "<b>Samplers.</b> DPM-Solver++ reaches 9.2% mean difference from 50-step output at 20 steps "
    "and Euler reaches 10.2%. DDPM remains 38.8% at 20 steps. Sampling 20 steps costs about "
    "3.75–3.90 seconds for DDIM, Euler, DPM-Solver++, and PNDM, versus 5.50–5.65 seconds at 30 "
    "steps. Step count improves sampler convergence, but CLIP scores do not monotonically improve.",
    styles["Small"],
))
story.append(PageBreak())

# Page 6
story.append(Paragraph("6. Analysis and Discussion", styles["H1Custom"]))
story.append(Paragraph("6.1 Text, Guidance, and Diversity", styles["H2Custom"]))
story.append(Paragraph(
    "The conditioning control is decisive: matched prompts have a mean CLIP score of 27.37, "
    "cyclic mismatches 7.82, and empty prompts 11.31. This large separation is stronger evidence "
    "for text sensitivity than CLIP baseline scores alone. However, CLIP itself is not the ground "
    "truth. It can reward superficial semantic overlap while missing rare attributes or compositional "
    "errors.",
    styles["BodyCustom"],
))
story.append(Paragraph("6.2 Parameter Sensitivity", styles["H2Custom"]))
story.append(Paragraph(
    "Guidance and seed similarity move together. Higher guidance narrows the output manifold and "
    "raises saturation, confirming that a public metric optimum can harm appearance diversity. "
    "Sampler choice controls convergence and runtime more consistently than small CLIP fluctuations "
    "do. Noise schedules are close on CLIP: linear DDIM is 25.97, cosine is 25.34, and scaled-linear "
    "is 25.82. DPM++ default and Karras sigmas score 25.86 and 25.62.",
    styles["BodyCustom"],
))
story.append(Paragraph("6.3 FID, Inception Score, and Generalization", styles["H2Custom"]))
story.append(Paragraph(
    "FID 290.16 is high, but the small generated and real comparison sets make this result sensitive "
    "to scene distribution and sample covariance. It should not be compared casually with benchmarks "
    "using 50,000 images. Inception Score 2.471 ± 0.186 indicates limited class diversity and weak "
    "confidence, but Inception-v3 was trained on ImageNet categories and may not represent Flickr30k "
    "people, activities, or photographic composition.",
    styles["BodyCustom"],
))
story.append(Paragraph("6.4 Model and Cost Trade-offs", styles["H2Custom"]))
model_table = [
    ["Choice", "Benefit", "Risk / cost"],
    ["CLIP + SD 1.5", "Strong prompt alignment", "1.07B active parameters; 512×512 generation"],
    ["BERT adapter", "Reuse alternative encoder", "Still 11.52 points below CLIP in this test"],
    ["LoRA rank 8", "1.6M trainable weights", "Training evidence only; held-out quality unresolved"],
    ["DPM++ / Euler, 20 steps", "≈3.75 s per image", "Reference difference 9–10%"],
]
story.append(table(model_table, [1.55*inch, 2.15*inch, 2.8*inch], font=7.5))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "The recommended operating point is PNDM or Euler/DPM-Solver++ at guidance 7.5, 20–30 steps "
    "depending on latency tolerance, and fixed seeds for reproducibility. For the smallest cost, "
    "Euler 20 steps is fast and close to a 50-step result. For the clearest prompt alignment, "
    "guidance 7.5 is preferred to over-guiding at 15.",
    styles["BodyCustom"],
))
story.append(PageBreak())

# Page 7
story.append(Paragraph("7. Ethical Considerations", styles["H1Custom"]))
story.append(Paragraph("7.1 Training Data Consent and Provenance", styles["H2Custom"]))
story.append(Paragraph(
    "Flickr30k and Stable Diffusion 1.5 are not equivalent forms of consent. Flickr30k captions "
    "and images were made available for academic use, yet the original photographers did not "
    "necessarily consent to use in a derivative generative system; Stable Diffusion's web-scale "
    "training provenance is less transparent. Because this project does not add new scraped training "
    "data, its direct data contribution is limited, but it reproduces and redistributes model behavior "
    "that inherits upstream omissions. Responsible use requires data cards, source/usage records, "
    "relevant license checks, opt-out mechanisms, and prohibition of private or sensitive material.",
    styles["BodyCustom"],
))
story.append(Paragraph("7.2 Copyright and Personalized or Public-Figure Outputs", styles["H2Custom"]))
story.append(Paragraph(
    "Generated outputs may imitate protected visual styles or replicate distinctive elements from "
    "training examples. Style imitation and copyright are legally and ethically distinct but both "
    "require restraint: this project should not present outputs as authored works, train on personal "
    "art archives without permission, or allow real-person impersonation. The Flickr30k subset is "
    "research-only under README documentation. A deployed system needs an opt-in model for user-uploaded "
    "style references, provenance metadata, content provenance, and a complaint and takedown workflow.",
    styles["BodyCustom"],
))
story.append(Paragraph("7.3 Deepfakes, Misinformation, and Dual Use", styles["H2Custom"]))
story.append(Paragraph(
    "The same conditioning controls that make scene generation useful can create realistic-looking "
    "fabrications. The risk is highest for public figures, minors, private individuals, elections, "
    "disasters, and intimate or defamatory claims. Open-access availability is not a complete mitigation "
    "for identity misuse. Controls should include visible and machine-readable watermarking, model "
    "and prompt logging, content credentials, face and public-person safeguards, and a refusal path "
    "for sexualized, violent, deceptive, or coercive prompts. Human review remains necessary because "
    "a detector or safety classifier may fail.",
    styles["BodyCustom"],
))
story.append(Paragraph("7.4 Bias, Representation, and Harm", styles["H2Custom"]))
story.append(Paragraph(
    "Web-trained distributions can encode racial, gender, occupational, disability, religious, and "
    "age stereotypes. Flickr30k itself may overrepresent Western and able-bodied perspectives. Metrics "
    "such as CLIP or FID do not reveal who is omitted or stereotyped. A serious evaluation should stratify "
    "prompts and outputs by social dimension where consented and legally appropriate, report demographic "
    "failure patterns, test counter-stereotypical prompts, and allow users to request more representative "
    "variants rather than silently optimizing only aggregate score.",
    styles["BodyCustom"],
))
story.append(PageBreak())

# Page 8
story.append(Paragraph("7.5 Environmental Cost and Governance", styles["H1Custom"]))
story.append(Paragraph(
    "This project consumed 20.9 minutes for the 202-image M2 sweep and 4.29 GB peak GPU memory for "
    "guidance runs. Adapter training peaked at 6.35 GB and 307.1 seconds. These measurements do not "
    "include the cost of upstream Stable Diffusion training. Even for local inference, unnecessary "
    "steps, duplicate seeds, and large batch runs increase energy use. Good practice is to select "
    "a fast converging sampler, cache embeddings, avoid re-generating, report GPU and wall time, "
    "and compare quality-per-watt rather than score alone.",
    styles["BodyCustom"],
))
story.append(Paragraph("7.6 Governance Measures", styles["H2Custom"]))
governance = [
    ["Area", "Concrete mitigation"],
    ["Consent / provenance", "License inventory, source records, data/use notices, opt-out route"],
    ["Copyright", "Style opt-in, takedown process, no false attribution, per-output provenance"],
    ["Deepfakes", "Identity safeguards, consent controls, watermarking, logging, incident response"],
    ["Bias", "Stratified qualitative evaluation, counter-stereotype tests, protected-harm review"],
    ["Environment", "20-step fast paths, caching, time/GPU reporting, avoid redundant sweeps"],
]
story.append(table(governance, [1.45*inch, 5.05*inch], font=7.6))
story.append(Spacer(1, 8))
story.append(Paragraph("8. Conclusion", styles["H1Custom"]))
story.append(Paragraph(
    "The project successfully integrated CLIP conditioning with a latent diffusion U-Net and "
    "confirmed that changing captions changes output. Guidance 7.5 provides a defensible balance "
    "of prompt alignment and diversity; 20-step Euler or DPM-Solver++ offers a practical speed "
    "trade-off. CLIP and adapter experiments show that text embedding compatibility strongly affects "
    "generation. LoRA adaptation is operationally plausible but requires held-out FID, Inception, "
    "CLIP, and human evaluation before quality claims.",
    styles["BodyCustom"],
))
story.append(Paragraph(
    "Future work should evaluate larger matched real/generated sets, test prompt composition and "
    "bias directly, benchmark quality per GPU-second and energy, and include a deployment threat "
    "model. The technical and ethical findings cannot be separated: a high CLIP score is not enough "
    "when the output contains a fabricated identity, reproduces protected style, hides provenance, "
    "or excludes groups from the learned concept space.",
    styles["BodyCustom"],
))
story.append(Paragraph("References", styles["H2Custom"]))
refs = (
    "[1] J. Ho, A. Jain, and P. Abbeel, “Denoising Diffusion Probabilistic Models,” NeurIPS, 2020. "
    "[2] J. Song, C. Meng, and S. Ermon, “Denoising Diffusion Implicit Models,” ICLR, 2021. "
    "[3] R. Rombach et al., “High-Resolution Image Synthesis with Latent Diffusion Models,” CVPR, 2022. "
    "[4] E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” arXiv:2106.09685, 2021. "
    "[5] A. Radford et al., “Learning Transferable Visual Models from Natural Language,” ICML, 2021. "
    "[6] M. Heusel et al., “GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium,” NeurIPS, 2017. "
    "[7] T. Salimans et al., “Improved Techniques for Training GANs,” NeurIPS, 2016."
)
story.append(Paragraph(refs, styles["Small"]))

doc.build(story)
print(OUT)
