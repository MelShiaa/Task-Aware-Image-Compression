import json
import sys
from pathlib import Path

# scripts/ is one level below the project root; add the root so mmc_codecs can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mmc_codecs.adaptive_codec import AdaptiveEncoder, LEVEL_MULT, load_label_map

IMAGES_DIR = PROJECT_ROOT / "data" / "coco" / "val2017"
SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "val_subset_ids.json"
MAPS_DIR = PROJECT_ROOT / "results" / "saliency_maps"
OUTPUT_DIR = PROJECT_ROOT / "results" / "mmc_outputs"
COMPRESSED_FILES_DIR = OUTPUT_DIR / "compressed_images"

QUALITIES = [30, 40, 50, 60, 70, 80]
MAP_KINDS = ["discrete_3level", "discrete_4level"]


if __name__ == "__main__":
    with open(SPLIT_FILE, mode="r") as f:
        split = json.load(f)

    image_ids = split["image_ids"]
    file_names = split["file_names"]

    for kind in MAP_KINDS:
        for q in QUALITIES:
            quality_dir = COMPRESSED_FILES_DIR / kind / f"{q}"
            quality_dir.mkdir(parents=True, exist_ok=True)
            for i in range(len(image_ids)):
                saliency_map = load_label_map(image_ids[i], kind=kind, maps_dir=MAPS_DIR)[0]  # only the map is needed
                enc = AdaptiveEncoder(IMAGES_DIR / file_names[i], saliency_map, LEVEL_MULT[kind])
                enc.encode(q, quality_dir / f"{image_ids[i]}.mmc")
                if not ((i + 1) % 25):
                    print(f"[{i+1}/{len(image_ids)}] done.\t kind: {kind} \tquality: {q}")
