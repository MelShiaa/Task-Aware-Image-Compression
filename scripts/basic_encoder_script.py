import json
import sys
from pathlib import Path

# scripts/ is one level below the project root; add the root so mmc_codecs can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mmc_codecs.base_codec import Encoder

IMAGES_DIR = PROJECT_ROOT / "data" / "coco" / "val2017"
SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "val_subset_ids.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "basic_mmc_outputs"
COMPRESSED_FILES_DIR = OUTPUT_DIR / "compressed_images"

QUALITIES = [30, 40, 50, 60, 70, 80]
# The basic codec ignores the importance map. The two folders are kept only so that
# the layout matches the adaptive outputs; their contents are identical.


if __name__ == "__main__":
    with open(SPLIT_FILE, mode="r") as f:
        split = json.load(f)

    image_ids = split["image_ids"]
    file_names = split["file_names"]


    for q in QUALITIES:
        quality_dir = COMPRESSED_FILES_DIR / f"{q}"
        quality_dir.mkdir(parents=True, exist_ok=True)
        for i in range(len(image_ids)):
            enc = Encoder(IMAGES_DIR / file_names[i])
            enc.encode(q, quality_dir / f"{image_ids[i]}.mmc")
            if not ((i + 1) % 25):
                print(f"[{i+1}/{len(image_ids)}] done.\tquality: {q}")
