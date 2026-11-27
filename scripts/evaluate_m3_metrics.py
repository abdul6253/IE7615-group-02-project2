import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image


def load_images(directory: Path, limit: int = None):
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    paths = sorted(
        p for p in directory.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No supported images found in {directory}")
    return paths


def compute_fid(real_dir: Path, generated_dir: Path, output_dir: Path):
    try:
        from cleanfid import fid
    except ImportError:
        return {"status": "not_run", "reason": "clean-fid is not installed"}

    real_paths = load_images(real_dir)
    generated_paths = load_images(generated_dir)
    if len(real_paths) < 10 or len(generated_paths) < 10:
        return {
            "status": "not_run",
            "reason": "FID requires at least 10 images in each set",
            "real_images": len(real_paths),
            "generated_images": len(generated_paths),
        }

    real_image_count = len(load_images(real_dir))
    generated_image_count = len(load_images(generated_dir))
    with ExitStack() as stack:
        if os.name == "nt":
            staging_root = Path(stack.enter_context(TemporaryDirectory(prefix="m3-fid-")))
            real_dir = stage_as_lossless_webp(real_dir, staging_root / "real")
            generated_dir = stage_as_lossless_webp(generated_dir, staging_root / "generated")
        value = float(fid.compute_fid(
            str(real_dir), str(generated_dir), mode="clean",
            num_workers=0, batch_size=50,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            use_dataparallel=torch.cuda.is_available(),
        ))
    return {
        "status": "ok",
        "fid": value,
        "real_images": real_image_count,
        "generated_images": generated_image_count,
        "mode": "clean",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def stage_as_lossless_webp(source_dir: Path, staging_dir: Path) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(load_images(source_dir)):
        with Image.open(path) as source:
            source.convert("RGB").save(
                staging_dir / f"{index:06d}.webp", format="WEBP", lossless=True
            )
    return staging_dir


def compute_inception_score(generated_dir: Path, splits: int, batch_size: int, seed: int):
    try:
        from torchmetrics.image.inception import InceptionScore
    except ImportError:
        return {"status": "not_run", "reason": "torchmetrics is not installed"}

    paths = load_images(generated_dir)
    if len(paths) < splits:
        return {
            "status": "not_run",
            "reason": f"Need at least {splits} images for {splits} IS splits",
            "generated_images": len(paths),
        }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = InceptionScore(splits=splits, normalize=False).to(device)
    metric.reset()
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = []
            for path in paths[start:start + batch_size]:
                image = Image.open(path).convert("RGB").resize((299, 299), Image.BICUBIC)
                array = np.asarray(image).copy()
                batch.append(torch.from_numpy(array).permute(2, 0, 1))
            tensor = torch.stack(batch).to(device)
            metric.update(tensor)
    torch.manual_seed(seed)
    mean, std = metric.compute()
    return {
        "status": "ok",
        "inception_score_mean": float(mean.cpu()),
        "inception_score_std": float(std.cpu()),
        "splits": splits,
        "generated_images": len(paths),
        "device": device,
        "seed": seed,
    }


def write_parameter_sensitivity(summary_path: Path, results_path: Path, output_dir: Path):
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    sensitivity = {}
    if "B_guidance" in summary:
        sensitivity["guidance"] = summary["B_guidance"]
    if "C_sampler_clip" in summary:
        sensitivity["sampler_steps_clip"] = summary["C_sampler_clip"]
    if "C_sampler_seconds" in summary:
        sensitivity["sampler_steps_seconds"] = summary["C_sampler_seconds"]
    if "D_schedule" in summary:
        sensitivity["schedule"] = summary["D_schedule"]

    if results_path.is_file():
        results = pd.read_csv(results_path)
        sensitivity["observed_rows"] = len(results)

    with (output_dir / "parameter_sensitivity.json").open("w", encoding="utf-8") as handle:
        json.dump(sensitivity, handle, indent=2)

    if "B_guidance" in summary:
        rows = pd.DataFrame(summary["B_guidance"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(rows["guidance"], rows["clip_score"], marker="o")
        axes[0].set(title="Guidance-scale sensitivity", xlabel="Guidance scale", ylabel="Mean CLIP score")
        axes[1].plot(rows["guidance"], rows["saturation"], marker="o", color="tab:red")
        axes[1].set(title="Guidance-scale saturation", xlabel="Guidance scale", ylabel="Mean saturation")
        fig.tight_layout()
        fig.savefig(output_dir / "guidance_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        if "seed_similarity" in rows:
            fig, axis = plt.subplots(figsize=(8, 5))
            points = axis.scatter(
                rows["seed_similarity"], rows["clip_score"],
                c=rows["guidance"], cmap="viridis", s=70,
            )
            for row in rows.itertuples():
                axis.annotate(
                    f"g={row.guidance:g}", (row.seed_similarity, row.clip_score),
                    xytext=(5, 4), textcoords="offset points", fontsize=8,
                )
            axis.set(
                title="Prompt alignment vs. seed variety",
                xlabel="Mean inter-seed CLIP similarity × 100 (higher = less variety)",
                ylabel="Prompt-image CLIP score × 100 (higher = better alignment)",
            )
            fig.colorbar(points, ax=axis, label="Guidance scale")
            fig.tight_layout()
            fig.savefig(output_dir / "alignment_diversity_tradeoff.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    if "C_sampler_clip" in summary:
        clip = pd.DataFrame(summary["C_sampler_clip"])
        seconds = pd.DataFrame(summary["C_sampler_seconds"])
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for sampler in clip.columns:
            axes[0].plot([int(x) for x in clip.index], clip[sampler], marker="o", label=sampler)
        axes[0].set(title="Sampler / steps CLIP", xlabel="Steps", ylabel="Mean CLIP score")
        axes[0].legend(fontsize=8)
        for sampler in seconds.columns:
            axes[1].plot([int(x) for x in seconds.index], seconds[sampler], marker="o", label=sampler)
        axes[1].set(title="Sampler / steps runtime", xlabel="Steps", ylabel="Seconds per image")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "sampler_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(8, 5))
        steps = sorted(int(value) for value in clip.index)
        for sampler in clip.columns:
            runtime = [float(seconds.loc[str(step), sampler]) for step in steps]
            alignment = [float(clip.loc[str(step), sampler]) for step in steps]
            axis.plot(runtime, alignment, marker="o", label=sampler)
            for step, x_value, y_value in zip(steps, runtime, alignment):
                axis.annotate(
                    str(step), (x_value, y_value), xytext=(4, 4),
                    textcoords="offset points", fontsize=8,
                )
        axis.set(
            title="Sampler alignment vs. compute (labels = steps)",
            xlabel="Recorded time per image on Tesla T4 (seconds)",
            ylabel="Mean CLIP image-text score × 100",
        )
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "quality_compute_tradeoff.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    if "D_schedule" in summary:
        rows = pd.DataFrame(summary["D_schedule"])
        fig, axis = plt.subplots(figsize=(10, 4))
        axis.bar(rows["schedule"], rows["clip_score"])
        axis.set(title="Noise-schedule sensitivity", ylabel="Mean CLIP score")
        axis.tick_params(axis="x", labelrotation=25)
        fig.tight_layout()
        fig.savefig(output_dir / "schedule_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Milestone 3 held-out metrics and sensitivity analysis")
    parser.add_argument("--real-images", type=Path, default=None)
    parser.add_argument("--generated-images", type=Path, default=Path("m2_generation/images/baseline"))
    parser.add_argument("--summary", type=Path, default=Path("m2_generation/summary.json"))
    parser.add_argument("--results", type=Path, default=Path("m2_generation/results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("m3_evaluation"))
    parser.add_argument("--is-splits", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-is-images", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fid = {"status": "not_run", "reason": "--real-images was not provided"}
    if args.real_images is not None:
        fid = compute_fid(args.real_images, args.generated_images, args.output_dir)

    is_result = compute_inception_score(args.generated_images, args.is_splits, args.batch_size, args.seed)
    write_parameter_sensitivity(args.summary, args.results, args.output_dir)

    report = {
        "fid": fid,
        "inception_score": is_result,
        "held_out_policy": {
            "test_split_only": True,
            "fixed_seeds": True,
            "disclosure": "Use the Flickr30k test split for real-image FID. Do not tune settings on test images.",
        },
    }
    with (args.output_dir / "quantitative_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Saved sensitivity outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
