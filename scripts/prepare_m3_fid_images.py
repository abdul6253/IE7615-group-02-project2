import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image


def center_crop_resize(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((size, size), Image.Resampling.LANCZOS)


def fetch_bytes(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Image request exhausted retries")


def save_reference(row: dict, output_dir: Path, image_size: int) -> None:
    filename = row["row"]["filename"]
    image_url = row["row"]["image"]["src"]
    with Image.open(BytesIO(fetch_bytes(image_url))) as source:
        image = center_crop_resize(source, image_size)
        image.save(output_dir / filename, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild the Flickr30k held-out reference images for M3 FID."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/flickr30k_subset"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/flickr30k_subset/fid_test_images")
    )
    args = parser.parse_args()

    metadata_path = args.dataset_dir / "metadata.csv"
    config_path = args.dataset_dir / "dataset_config.json"
    if not metadata_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Expected metadata.csv and dataset_config.json under {args.dataset_dir}"
        )

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        test_filenames = {
            row["filename"]
            for row in csv.DictReader(handle)
            if row.get("split") == "test"
        }
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    if not test_filenames:
        raise ValueError(f"No test-split filenames found in {metadata_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    missing = set(test_filenames)
    for filename in tuple(missing):
        image_path = args.output_dir / filename
        if image_path.is_file():
            try:
                with Image.open(image_path) as image:
                    if image.size == (config["image_size"], config["image_size"]):
                        missing.remove(filename)
            except OSError:
                pass

    missing_filenames = sorted(missing)
    for start in range(0, len(missing_filenames), 20):
        batch = missing_filenames[start:start + 20]
        where = " OR ".join(f'"filename"=\'{filename}\'' for filename in batch)
        query = urlencode({
            "dataset": config["dataset"],
            "config": "default",
            "split": "test",
            "where": where,
            "length": str(len(batch)),
        })
        response = json.loads(fetch_bytes(f"https://datasets-server.huggingface.co/filter?{query}"))
        rows = response.get("rows", [])
        rows_by_filename = {row["row"]["filename"]: row for row in rows}
        absent = set(batch) - set(rows_by_filename)
        if absent:
            raise RuntimeError(f"Hugging Face did not return requested filenames: {sorted(absent)[:5]}")

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(save_reference, rows_by_filename[filename], args.output_dir, config["image_size"])
                for filename in batch
            ]
            for completed, future in enumerate(as_completed(futures), start=1):
                future.result()
                if completed % 5 == 0 or completed == len(batch):
                    print(f"Downloaded batch {start // 20 + 1}: {completed}/{len(batch)} images")

    print(f"Prepared {len(test_filenames)} held-out images in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()