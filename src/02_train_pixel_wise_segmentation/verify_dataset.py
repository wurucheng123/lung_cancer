"""
Dataset Verification Script

This script verifies that the prepared dataset is correctly formatted
and ready for training with train_script.py.

It checks:
- Directory structure
- File counts and matching
- Image sizes
- Mask values
- Data integrity
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np
from collections import Counter
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Dataset directory to verify
DATASET_DIR = "../../data/processed/UKK_L1_SEGM"

# Expected image size (width, height)
EXPECTED_SIZE = (512, 512)

# Expected classes (from classes.txt)
EXPECTED_CLASSES = {
    0: "NON-ANNOTATED PIXELS",
    1: "TUMOR",
    2: "TUMOR_STROMA",
    3: "NECROTIC_DEBRIS",
    4: "MUCIN",
    5: "BENIGN_LUNG",
    6: "BENIGN_CONNECTIVE_TISSUE",
    7: "BLEEDING/BLOOD",
    8: "BRONCHIAL_MUCOSA",
    9: "CARTILAGE",
    10: "PERIBRONCHIAL_GLANDS",
    11: "INFLAMMATORY_INFILTRATE",
    12: "BACKGROUND",
}

# ============================================================================
# VERIFICATION FUNCTIONS
# ============================================================================


def check_directory_structure(dataset_dir):
    """Check if the directory structure is correct."""
    print("\n" + "=" * 80)
    print("1. Checking Directory Structure")
    print("=" * 80)

    required_dirs = ["train/image", "train/mask", "val/image", "val/mask"]

    all_exist = True
    for dir_path in required_dirs:
        full_path = dataset_dir / dir_path
        if full_path.exists() and full_path.is_dir():
            print(f"✓ {dir_path:20s} exists")
        else:
            print(f"✗ {dir_path:20s} MISSING")
            all_exist = False

    return all_exist


def check_file_counts(dataset_dir):
    """Check file counts and matching between images and masks."""
    print("\n" + "=" * 80)
    print("2. Checking File Counts and Matching")
    print("=" * 80)

    results = {}

    for split in ["train", "val"]:
        image_dir = dataset_dir / split / "image"
        mask_dir = dataset_dir / split / "mask"

        # Get file lists
        image_files = set([f.stem for f in image_dir.glob("*.jpg")])
        mask_files = set([f.stem for f in mask_dir.glob("*.png")])

        # Check matching
        missing_masks = image_files - mask_files
        missing_images = mask_files - image_files

        results[split] = {
            "image_count": len(image_files),
            "mask_count": len(mask_files),
            "matching": len(missing_masks) == 0 and len(missing_images) == 0,
            "missing_masks": len(missing_masks),
            "missing_images": len(missing_images),
        }

        print(f"\n{split.upper()} set:")
        print(f"  Images: {len(image_files)}")
        print(f"  Masks:  {len(mask_files)}")

        if results[split]["matching"]:
            print(f"  ✓ All images have corresponding masks")
        else:
            if missing_masks:
                print(f"  ✗ {len(missing_masks)} images without masks")
            if missing_images:
                print(f"  ✗ {len(missing_images)} masks without images")

    return results


def check_image_sizes(dataset_dir, sample_size=50):
    """Check if images have the expected size."""
    print("\n" + "=" * 80)
    print(f"3. Checking Image Sizes (sampling {sample_size} files per split)")
    print("=" * 80)

    all_correct = True

    for split in ["train", "val"]:
        image_dir = dataset_dir / split / "image"
        mask_dir = dataset_dir / split / "mask"

        image_files = sorted(list(image_dir.glob("*.jpg")))[:sample_size]

        incorrect_sizes = []

        print(f"\n{split.upper()} set:")
        for img_file in tqdm(image_files, desc=f"Checking {split}"):
            # Check image size
            img = Image.open(img_file)
            if img.size != EXPECTED_SIZE:
                incorrect_sizes.append((img_file.name, img.size, "image"))

            # Check mask size
            mask_file = mask_dir / (img_file.stem + ".png")
            if mask_file.exists():
                mask = Image.open(mask_file)
                if mask.size != EXPECTED_SIZE:
                    incorrect_sizes.append((mask_file.name, mask.size, "mask"))

        if incorrect_sizes:
            print(f"  ✗ Found {len(incorrect_sizes)} files with incorrect size:")
            for filename, size, file_type in incorrect_sizes[:5]:
                print(
                    f"    - {filename} ({file_type}): {size} (expected {EXPECTED_SIZE})"
                )
            if len(incorrect_sizes) > 5:
                print(f"    ... and {len(incorrect_sizes) - 5} more")
            all_correct = False
        else:
            print(f"  ✓ All sampled files have correct size {EXPECTED_SIZE}")

    return all_correct


def check_mask_values(dataset_dir, sample_size=50):
    """Check if mask values are within expected range."""
    print("\n" + "=" * 80)
    print(f"4. Checking Mask Values (sampling {sample_size} files)")
    print("=" * 80)

    all_valid = True
    global_class_counts = Counter()

    for split in ["train", "val"]:
        mask_dir = dataset_dir / split / "mask"
        mask_files = sorted(list(mask_dir.glob("*.png")))[:sample_size]

        invalid_values = set()

        print(f"\n{split.upper()} set:")
        for mask_file in tqdm(mask_files, desc=f"Checking {split}"):
            mask = np.array(Image.open(mask_file))
            unique_values = np.unique(mask)

            # Check if all values are in expected range
            for val in unique_values:
                if val not in EXPECTED_CLASSES:
                    invalid_values.add(val)
                else:
                    global_class_counts[val] += np.sum(mask == val)

        if invalid_values:
            print(f"  ✗ Found invalid mask values: {sorted(invalid_values)}")
            print(f"    Expected values: {sorted(EXPECTED_CLASSES.keys())}")
            all_valid = False
        else:
            print(f"  ✓ All mask values are valid")

    # Print class distribution
    print("\n" + "-" * 80)
    print("Class Distribution (in sampled files):")
    print("-" * 80)
    total_pixels = sum(global_class_counts.values())

    for class_id in sorted(EXPECTED_CLASSES.keys()):
        count = global_class_counts.get(class_id, 0)
        percentage = (count / total_pixels * 100) if total_pixels > 0 else 0
        class_name = EXPECTED_CLASSES[class_id]
        print(
            f"  Class {class_id:2d} ({class_name:30s}): {count:12d} pixels ({percentage:5.2f}%)"
        )

    return all_valid


def check_data_integrity(dataset_dir, sample_size=10):
    """Check if files can be opened without errors."""
    print("\n" + "=" * 80)
    print(f"5. Checking Data Integrity (sampling {sample_size} files)")
    print("=" * 80)

    all_valid = True

    for split in ["train", "val"]:
        image_dir = dataset_dir / split / "image"
        mask_dir = dataset_dir / split / "mask"

        image_files = sorted(list(image_dir.glob("*.jpg")))[:sample_size]

        corrupted_files = []

        print(f"\n{split.upper()} set:")
        for img_file in tqdm(image_files, desc=f"Checking {split}"):
            try:
                # Try to open and read image
                img = Image.open(img_file)
                img.load()

                # Try to open and read mask
                mask_file = mask_dir / (img_file.stem + ".png")
                if mask_file.exists():
                    mask = Image.open(mask_file)
                    mask.load()
            except Exception as e:
                corrupted_files.append((img_file.name, str(e)))

        if corrupted_files:
            print(f"  ✗ Found {len(corrupted_files)} corrupted files:")
            for filename, error in corrupted_files:
                print(f"    - {filename}: {error}")
            all_valid = False
        else:
            print(f"  ✓ All sampled files can be opened successfully")

    return all_valid


# ============================================================================
# MAIN VERIFICATION
# ============================================================================


def main():
    print("=" * 80)
    print("DATASET VERIFICATION SCRIPT")
    print("=" * 80)

    # Get absolute path
    script_dir = Path(__file__).parent
    dataset_dir = (script_dir / DATASET_DIR).resolve()

    print(f"\nDataset directory: {dataset_dir}")

    # Check if directory exists
    if not dataset_dir.exists():
        print(f"\n✗ ERROR: Dataset directory does not exist!")
        print(f"  Expected: {dataset_dir}")
        print(f"\nPlease run prepare_dataset.py first.")
        return False

    # Run all checks
    checks = []

    checks.append(("Directory Structure", check_directory_structure(dataset_dir)))
    checks.append(("File Counts", check_file_counts(dataset_dir)))
    checks.append(("Image Sizes", check_image_sizes(dataset_dir)))
    checks.append(("Mask Values", check_mask_values(dataset_dir)))
    checks.append(("Data Integrity", check_data_integrity(dataset_dir)))

    # Print summary
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)

    all_passed = True
    for check_name, result in checks:
        if isinstance(result, bool):
            status = "✓ PASS" if result else "✗ FAIL"
            if not result:
                all_passed = False
        else:
            status = "✓ PASS"
        print(f"{check_name:25s}: {status}")

    print("\n" + "=" * 80)
    if all_passed:
        print("✓ ALL CHECKS PASSED!")
        print("=" * 80)
        print("\nYour dataset is ready for training.")
        print(f"\nTo start training, update train_script.py with:")
        print(f"  DATA_DIR = '{dataset_dir}'")
    else:
        print("✗ SOME CHECKS FAILED")
        print("=" * 80)
        print("\nPlease review the errors above and fix them before training.")

    return all_passed


if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
