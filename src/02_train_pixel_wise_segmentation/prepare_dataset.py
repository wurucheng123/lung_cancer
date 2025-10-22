"""
Dataset Preparation Script for UKK_L1_SEGM

This script splits the UKK_L1_SEGM dataset into training and validation sets,
and organizes them in the format required by train_script.py.

Output structure:
    processed/
    ├── train/
    │   ├── image/
    │   └── mask/
    └── val/
        ├── image/
        └── mask/
"""

import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

# Source data directory (UKK_L1_SEGM)
SOURCE_DIR = "../../data/raw/UKK_L1_SEGM"

# Output directory
OUTPUT_DIR = "../../data/processed/UKK_L1_SEGM"

# Train/validation split ratio
TRAIN_RATIO = 0.8  # 80% for training, 20% for validation

# Random seed for reproducibility
RANDOM_SEED = 42

# Whether to copy files (True) or create symbolic links (False)
# Symbolic links save disk space but may not work on all systems
COPY_FILES = True

# ============================================================================
# MAIN SCRIPT
# ============================================================================


def main():
    print("=" * 80)
    print("UKK_L1_SEGM Dataset Preparation Script")
    print("=" * 80)

    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)

    # Get the script's directory to construct absolute paths
    script_dir = Path(__file__).parent
    source_dir = (script_dir / SOURCE_DIR).resolve()
    output_dir = (script_dir / OUTPUT_DIR).resolve()

    # Validate source directory
    source_image_dir = source_dir / "image"
    source_mask_dir = source_dir / "mask"

    if not source_image_dir.exists():
        raise FileNotFoundError(f"Source image directory not found: {source_image_dir}")
    if not source_mask_dir.exists():
        raise FileNotFoundError(f"Source mask directory not found: {source_mask_dir}")

    print(f"\nSource directory: {source_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Train ratio: {TRAIN_RATIO:.1%}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Copy files: {COPY_FILES}")

    # Get all image files
    image_files = sorted(
        [f for f in os.listdir(source_image_dir) if f.endswith(".jpg")]
    )
    print(f"\nTotal images found: {len(image_files)}")

    if len(image_files) == 0:
        raise ValueError("No image files found in source directory!")

    # Verify that each image has a corresponding mask
    print("\nVerifying image-mask pairs...")
    valid_files = []
    missing_masks = []

    for img_file in tqdm(image_files, desc="Checking files"):
        # Get corresponding mask filename (same name but .png extension)
        mask_file = img_file.replace(".jpg", ".png")
        mask_path = source_mask_dir / mask_file

        if mask_path.exists():
            valid_files.append(img_file)
        else:
            missing_masks.append(img_file)

    if missing_masks:
        print(f"\nWarning: {len(missing_masks)} images without corresponding masks:")
        for f in missing_masks[:10]:  # Show first 10
            print(f"  - {f}")
        if len(missing_masks) > 10:
            print(f"  ... and {len(missing_masks) - 10} more")

    print(f"\nValid image-mask pairs: {len(valid_files)}")

    # Shuffle the files
    random.shuffle(valid_files)

    # Split into train and validation
    split_idx = int(len(valid_files) * TRAIN_RATIO)
    train_files = valid_files[:split_idx]
    val_files = valid_files[split_idx:]

    print(
        f"\nTrain set: {len(train_files)} samples ({len(train_files) / len(valid_files):.1%})"
    )
    print(
        f"Validation set: {len(val_files)} samples ({len(val_files) / len(valid_files):.1%})"
    )

    # Create output directory structure
    print("\nCreating output directory structure...")
    output_train_image = output_dir / "train" / "image"
    output_train_mask = output_dir / "train" / "mask"
    output_val_image = output_dir / "val" / "image"
    output_val_mask = output_dir / "val" / "mask"

    for dir_path in [
        output_train_image,
        output_train_mask,
        output_val_image,
        output_val_mask,
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {dir_path}")

    # Copy/link files
    def process_files(file_list, split_name, dest_image_dir, dest_mask_dir):
        print(f"\nProcessing {split_name} set...")
        for img_file in tqdm(file_list, desc=f"Copying {split_name}"):
            # Source paths
            src_image = source_image_dir / img_file
            src_mask = source_mask_dir / img_file.replace(".jpg", ".png")

            # Destination paths
            dst_image = dest_image_dir / img_file
            dst_mask = dest_mask_dir / img_file.replace(".jpg", ".png")

            # Copy or link
            if COPY_FILES:
                shutil.copy2(src_image, dst_image)
                shutil.copy2(src_mask, dst_mask)
            else:
                # Create symbolic links
                if dst_image.exists():
                    dst_image.unlink()
                if dst_mask.exists():
                    dst_mask.unlink()
                dst_image.symlink_to(src_image)
                dst_mask.symlink_to(src_mask)

    # Process train and validation sets
    process_files(train_files, "train", output_train_image, output_train_mask)
    process_files(val_files, "validation", output_val_image, output_val_mask)

    # Save file lists for reference
    print("\nSaving file lists...")
    train_list_file = output_dir / "train_files.txt"
    val_list_file = output_dir / "val_files.txt"

    with open(train_list_file, "w") as f:
        f.write("\n".join(sorted(train_files)))
    print(f"  Train list saved to: {train_list_file}")

    with open(val_list_file, "w") as f:
        f.write("\n".join(sorted(val_files)))
    print(f"  Validation list saved to: {val_list_file}")

    # Create a summary file
    summary_file = output_dir / "dataset_info.txt"
    with open(summary_file, "w") as f:
        f.write("UKK_L1_SEGM Dataset Split Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Source directory: {source_dir}\n")
        f.write(f"Output directory: {output_dir}\n")
        f.write(f"Random seed: {RANDOM_SEED}\n")
        f.write(f"Train ratio: {TRAIN_RATIO:.1%}\n\n")
        f.write(f"Total valid samples: {len(valid_files)}\n")
        f.write(f"Training samples: {len(train_files)}\n")
        f.write(f"Validation samples: {len(val_files)}\n\n")
        if missing_masks:
            f.write(f"Images without masks: {len(missing_masks)}\n")
    print(f"  Summary saved to: {summary_file}")

    print("\n" + "=" * 80)
    print("Dataset preparation completed successfully!")
    print("=" * 80)
    print(f"\nYou can now use this path in train_script.py:")
    print(f"  DATA_DIR = '{output_dir}'")
    print("\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
