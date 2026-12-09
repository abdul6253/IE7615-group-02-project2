"""Generate images from a caption with our pipeline (inference).

CLIP text encoder -> our own conditioning path (prompt_embeds) -> Stable Diffusion 1.5 -> 512x512 image.
Default settings = configuration B (our recommended setting): DPM-Solver++, 20 steps, guidance 7.5.

Examples (from the repository root, on a machine with an NVIDIA GPU):
    python scripts/generate.py "a red fox sitting in the snow at sunset"
    python scripts/generate.py "two cats sleeping on a sofa" --seeds 42 43 44 45 --guidance 5 --out outputs/cats
    python scripts/generate.py "a fisherman in a small boat on a misty lake" --sampler pndm --steps 30
"""
import argparse, os, time, json
import torch
from diffusers import StableDiffusionPipeline, PNDMScheduler, DPMSolverMultistepScheduler

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SAMPLERS = {"dpm": DPMSolverMultistepScheduler, "pndm": PNDMScheduler}


def main():
    ap = argparse.ArgumentParser(description="Text-to-image with our prompt_embeds pipeline (Group 02).")
    ap.add_argument("prompt", help="the caption, in quotes")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="one image per seed (default: 42)")
    ap.add_argument("--guidance", type=float, default=7.5, help="guidance scale (default 7.5; 3 = more natural, 12 = more literal)")
    ap.add_argument("--steps", type=int, default=20, help="denoising steps (default 20)")
    ap.add_argument("--sampler", choices=SAMPLERS, default="dpm", help="dpm = DPM-Solver++ (default), pndm = SD 1.5 default")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs/)")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cpu":
        print("No GPU found: this will be very slow (several minutes per image).")

    pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL, torch_dtype=dtype).to(device)
    pipe.scheduler = SAMPLERS[a.sampler].from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def encode(texts):
        # our conditioning path: caption -> 77 tokens -> CLIP text encoder -> 77 x 768 embedding
        ids = pipe.tokenizer(texts, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(device)
        return pipe.text_encoder(ids)[0]

    n = len(a.seeds)
    cond = encode([a.prompt] * n)
    unc = encode([""]).expand(n, -1, -1).contiguous()          # empty caption, needed for guidance
    gens = [torch.Generator(device=device).manual_seed(s) for s in a.seeds]
    t0 = time.time()
    out = pipe(prompt_embeds=cond, negative_prompt_embeds=unc, num_inference_steps=a.steps,
               guidance_scale=a.guidance, height=512, width=512, generator=gens)
    secs = (time.time() - t0) / n

    os.makedirs(a.out, exist_ok=True)
    flags = out.nsfw_content_detected or [False] * n
    log = []
    for seed, img, fl in zip(a.seeds, out.images, flags):
        path = os.path.join(a.out, f"seed{seed}.jpg")
        img.save(path, quality=92)
        log.append({"file": path, "prompt": a.prompt, "seed": seed, "sampler": a.sampler, "steps": a.steps,
                    "guidance": a.guidance, "safety_flagged": bool(fl), "generated": "AI-generated image"})
        print(f"saved {path}" + ("  (blocked by the safety checker: black image)" if fl else ""))
    with open(os.path.join(a.out, "generation_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"{secs:.2f} s per image on {device}")


if __name__ == "__main__":
    main()
