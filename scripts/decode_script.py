import json
import sys
from pathlib import Path

# scripts/ is one level below the project root; add the root so mmc_codecs can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from mmc_codecs.adaptive_codec import AdaptiveDecoder

SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "val_subset_ids.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "mmc_outputs"
COMPRESSED_FILES_DIR = OUTPUT_DIR / "compressed_images"
DECOMPRESSED_FILES_DIR = OUTPUT_DIR / "decompressed_images"

QUALITIES = [30, 40, 50, 60, 70, 80]
MAP_KINDS = ["discrete_3level", "discrete_4level"]


if __name__ == "__main__":
    with open(SPLIT_FILE, mode="r") as f:
        split = json.load(f)

    image_ids = split["image_ids"][:5]
    file_names = split["file_names"][:5]

    for kind in MAP_KINDS:
        for q in QUALITIES:
            quality_dir = COMPRESSED_FILES_DIR / kind / f"{q}"
            dec_quality_dir = DECOMPRESSED_FILES_DIR / kind / f"{q}"
            dec_quality_dir.mkdir(parents=True, exist_ok=True)
            for i in range(len(image_ids)):
                decoded_img = AdaptiveDecoder(quality_dir / f"{image_ids[i]}.mmc").decode()
                out_path = dec_quality_dir / f"{Path(file_names[i]).stem}_dec.png"
                Image.fromarray(decoded_img).save(out_path, format="PNG", compress_level=6, optimize=False)
                if not ((i + 1) % 25):
                    print(f"[{i+1}/{len(image_ids)}] done.\t kind: {kind} \tquality: {q}")
