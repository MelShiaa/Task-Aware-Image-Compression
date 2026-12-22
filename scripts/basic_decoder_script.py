import numpy as np
from pathlib import Path
import json
from PIL import Image
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mmc_codecs.base_codec import Decoder


SPLIT_FILE = PROJECT_ROOT / "data" / "splits" / "val_subset_ids.json"
COMPRESSED_FILES_DIR = PROJECT_ROOT / "results" / "basic_mmc_outputs" / "compressed_images"
DECOMPRESSED_FILES_DIR = (
    PROJECT_ROOT / "results" / "basic_mmc_outputs" / "decompressed_images"
)



if __name__ == "__main__":
    
    with open(SPLIT_FILE, mode="r") as f:
        split = json.load(f)
        
    image_ids = split["image_ids"]
    file_names = split["file_names"]
    
    
    QUALITIES = [30, 40, 50, 60, 70, 80]
    MAP_KINDS = ["discrete_3level", "discrete_4level"]  



    for q in QUALITIES:
        quality_dir = COMPRESSED_FILES_DIR / f"{q}"
        dec_quality_dir = DECOMPRESSED_FILES_DIR / f"{q}"
        dec_quality_dir.mkdir(parents=True, exist_ok=True)            
        for i in range(len(image_ids)):
            mmc_addr = quality_dir / f"{image_ids[i]}.mmc"
            dec_image_dir = dec_quality_dir / f"{file_names[i][:-4]}_bdec.png"
            decoder = Decoder(mmc_addr)
            decoded_img = decoder.decode()
            img = Image.fromarray(decoded_img, mode="RGB")
            img.save(dec_image_dir, format="PNG", compress_level=6, optimize=False)
            if not ((i+1) % 25):
                print(f"[{i+1}/{len(image_ids)}] done.\tquality: {q}")               
                

            

    


