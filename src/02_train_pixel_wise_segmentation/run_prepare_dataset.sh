#!/bin/bash

# ============================================================================
# Quick Start Script for Dataset Preparation
# ============================================================================
# This script helps you prepare the UKK_L1_SEGM dataset for training.
# It will split the dataset into train/val sets and organize them properly.
# ============================================================================

set -e  # Exit on error

echo "============================================================================"
echo "UKK_L1_SEGM Dataset Preparation"
echo "============================================================================"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found. Please install Python 3."
    exit 1
fi

echo "Python version:"
python3 --version
echo ""

# Check if source dataset exists
SOURCE_DIR="../../data/raw/UKK_L1_SEGM"
if [ ! -d "$SOURCE_DIR" ]; then
    echo "Error: Source dataset not found at $SOURCE_DIR"
    echo "Please ensure UKK_L1_SEGM is downloaded to data/raw/"
    exit 1
fi

echo "✓ Source dataset found: $SOURCE_DIR"
echo ""

# Check if required Python packages are available
echo "Checking required packages..."
python3 -c "import tqdm" 2>/dev/null || {
    echo "Warning: tqdm package not found. Installing..."
    python3 -m pip install tqdm --user
}

echo "✓ All required packages available"
echo ""

# Run the preparation script
echo "Running dataset preparation script..."
echo "This may take a few minutes depending on your system..."
echo ""

python3 prepare_dataset.py

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "============================================================================"
    echo "✓ Dataset preparation completed successfully!"
    echo "============================================================================"
    echo ""
    echo "Next steps:"
    echo "1. Check the output in: data/processed/UKK_L1_SEGM/"
    echo "2. Review the dataset_info.txt file for split details"
    echo "3. Update DATA_DIR in train_script.py to:"
    echo "   DATA_DIR = '<absolute_path>/data/processed/UKK_L1_SEGM'"
    echo "4. Run train_script.py to start training"
    echo ""
else
    echo ""
    echo "Error: Dataset preparation failed. Please check the error messages above."
    exit 1
fi
