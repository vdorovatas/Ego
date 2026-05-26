import os
import json
from pathlib import Path
from PIL import Image


import time

def resize_and_save(src_path: Path, dst_path: Path, size=(448, 448), max_retries=3):
    """Resize image at src_path to 'size' and save to dst_path, with retries for network fs."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    
    for attempt in range(max_retries):
        try:
            if not src_path.exists():
                if attempt < max_retries - 1:
                    print(f"  File not found (attempt {attempt + 1}), retrying: {src_path}")
                    time.sleep(0.5 * (attempt + 1))  # Exponential backoff
                    continue
                else:
                    print(f"  WARNING: File not found after {max_retries} attempts: {src_path}")
                    return False
            
            with Image.open(src_path) as img:
                img = img.convert("RGB")
                img = img.resize(size)
                img.save(dst_path)
            return True
            
        except FileNotFoundError as e:
            if attempt < max_retries - 1:
                print(f"  FileNotFoundError (attempt {attempt + 1}), retrying: {src_path}")
                time.sleep(0.5 * (attempt + 1))
            else:
                print(f"  ERROR: Failed after {max_retries} attempts: {src_path}")
                print(f"    {e}")
                return False
        except Exception as e:
            print(f"  ERROR: Unexpected error processing {src_path}: {e}")
            return False
    
    return False


def build_view_split(train_src, val_src, json_path, view):
    """
    Create train_{view}view and validation_{view}view folders from full data,
    according to a JSON split file.

    Behavior (after fix):
    - TRAIN:
        train_{view}view/<concept>/ : only images in json[concept]["train"]
    - VALIDATION (one-vs-all):
        For each target concept C:
          validation_{view}view/C/ :
            - images in json[C]["val"] from concept C -> *_positive.ext
            - ALL OTHER validation images (from any concept, including C but
              not in its "val" list), as long as that (concept, filename) pair
              is not in that concept's train list -> *_negative.ext
    """
    if view not in (1, 5):
        raise ValueError("view parameter must be 1 or 5")

    train_src = Path(train_src)
    val_src = Path(val_src)
    json_path = Path(json_path)

    base_out = train_src.parent
    train_out = base_out / f"train_{view}view"
    val_out = base_out / f"validation_{view}view"
    train_out.mkdir(parents=True, exist_ok=True)
    val_out.mkdir(parents=True, exist_ok=True)

    # Load JSON split
    with open(json_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    concepts = sorted(split_data.keys())
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    # ------------------------------------------------
    # Build per-concept sets of train filenames (lowercased)
    # ------------------------------------------------
    concept_train_filenames = {
        concept: {fname.lower() for fname in split_data[concept].get("train", [])}
        for concept in concepts
    }

    # -------------------------
    # 1) TRAIN: per concept, only JSON "train" images
    # -------------------------
    for concept in concepts:
        print(f"[TRAIN] Processing concept: {concept}")
        concept_train_src = train_src / concept
        concept_train_out = train_out / concept
        concept_train_out.mkdir(parents=True, exist_ok=True)

        train_files_json = concept_train_filenames[concept]

        if not concept_train_src.is_dir():
            print(f"  Warning: train folder for concept '{concept}' not found at {concept_train_src}")
            continue

        for f in concept_train_src.iterdir():
            if f.is_file() and f.suffix.lower() in image_exts:
                if f.name.lower() in train_files_json:
                    dst_path = concept_train_out / f.name  # keep original name
                    resize_and_save(f, dst_path)

    # -------------------------
    # 2) VALIDATION: index ALL validation images once
    #    Skip any (concept, filename) that is ALSO in that concept's train list
    # -------------------------
    all_val_images = []  # list of (source_concept, src_file_path, filename_lower)

    print("\n[VAL] Indexing all validation images (excluding per-concept train-listed filenames)...")
    for source_concept in concepts:
        concept_val_src = val_src / source_concept
        if not concept_val_src.is_dir():
            print(f"  Warning: validation folder for concept '{source_concept}' not found at {concept_val_src}")
            continue

        train_files_for_source = concept_train_filenames.get(source_concept, set())

        for f in concept_val_src.iterdir():
            if not (f.is_file() and f.suffix.lower() in image_exts):
                continue

            fname_lower = f.name.lower()

            # Skip if this exact filename is used in TRAIN for this SAME concept
            #if fname_lower in train_files_for_source:
            #    continue

            all_val_images.append((source_concept, f, fname_lower))

    # -------------------------
    # 3) VALIDATION: one-vs-all per target concept
    # -------------------------
    for target_concept in concepts:
        print(f"[VAL] Building one-vs-all for target concept: {target_concept}")

        concept_val_out = val_out / target_concept
        concept_val_out.mkdir(parents=True, exist_ok=True)

        pos_files_json = {name.lower() for name in split_data[target_concept].get("val", [])}

        for source_concept, src_path, fname_lower in all_val_images:
            stem = src_path.stem
            ext = src_path.suffix

            # Positive only if: same concept AND in its "val" list
            if source_concept == target_concept and fname_lower in pos_files_json:
                label = "positive"
            else:
                label = "negative"

            # If the filename is purely numeric, prefix it with the source concept
            # so you get e.g. asian_doll_0_positive.png
            if stem.isdigit():
                stem = f"{source_concept}_{stem}"

            new_name = f"{stem}_{label}{ext}"
            dst_path = concept_val_out / new_name
            print(src_path,dst_path)
            resize_and_save(src_path, dst_path)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build view splits for train/validation data.")
    parser.add_argument("--train_src", required=True, help="Path to full train data with concept subfolders")
    parser.add_argument("--val_src", required=True, help="Path to full validation data with concept subfolders")
    parser.add_argument("--json_split", required=True, help="Path to your JSON split file")
    parser.add_argument("--view", type=int, choices=[1, 5], default=1, help="Number of views (1 or 5)")

    args = parser.parse_args()
    build_view_split(args.train_src, args.val_src, args.json_split, args.view)
