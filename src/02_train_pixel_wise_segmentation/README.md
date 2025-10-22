# Pixel-wise Segmentation Training

This directory contains scripts for training deep learning models for pixel-wise segmentation of lung cancer histopathology images.

## 📁 Directory Contents

- **`train_script.py`** - Main training script for pixel-wise segmentation models
- **`dataset_v2.py`** - Custom dataset classes with balanced sampling and data augmentation
- **`prepare_dataset.py`** - Script to split and prepare the UKK_L1_SEGM dataset
- **`verify_dataset.py`** - Script to verify the prepared dataset is correctly formatted
- **`run_prepare_dataset.sh`** - Convenience shell script for dataset preparation
- **`README_prepare_dataset.md`** - Detailed documentation for dataset preparation
- **`QUICKSTART_CN.md`** - Quick start guide in Chinese

## 🚀 Quick Start

### Step 1: Prepare the Dataset

Run the dataset preparation script to split UKK_L1_SEGM into train/val sets:

```bash
# Option 1: Using the shell script
bash run_prepare_dataset.sh

# Option 2: Direct Python execution
python3 prepare_dataset.py
```

This will create the following structure in `data/processed/UKK_L1_SEGM/`:
```
UKK_L1_SEGM/
├── train/
│   ├── image/     # Training images (80% of data)
│   └── mask/      # Training masks
├── val/
│   ├── image/     # Validation images (20% of data)
│   └── mask/      # Validation masks
├── train_files.txt
├── val_files.txt
└── dataset_info.txt
```

### Step 2: Verify the Dataset (Optional but Recommended)

```bash
python3 verify_dataset.py
```

This will check:
- ✓ Directory structure
- ✓ File counts and matching
- ✓ Image sizes (512×512)
- ✓ Mask values (0-12)
- ✓ Data integrity

### Step 3: Configure Training Parameters

Edit `train_script.py` and update the following key parameters:

```python
# Line ~52: Update to your dataset path
DATA_DIR = '/absolute/path/to/lung_cancer/data/processed/UKK_L1_SEGM'

# Line ~24: Choose your network architecture
NET = 'unet++'  # Options: 'unet', 'deeplabv3plus', 'unet++'

# Line ~33: Choose your encoder
ENCODER = 'timm-efficientnet-b0'  # Options: 'resnet50', 'timm-efficientnet-b0/b1/b2/b3'

# Line ~54: Number of training epochs
N_EPOCHS = 45

# Line ~56: Number of classes (including background class 0)
CLASSES = 13  # For UKK_L1_SEGM: 0-12

# Line ~80: Model save path
MODEL_SAVE_NAME = '/path/to/save/checkpoints/model_E'
```

### Step 4: Start Training

```bash
python3 train_script.py
```

The training script will:
1. Load and preprocess the dataset with balanced sampling
2. Initialize the model with pretrained ImageNet weights
3. Train for the specified number of epochs
4. Save model checkpoints after each epoch
5. Display training and validation metrics

## 📊 Dataset Information

### UKK_L1_SEGM Classes

The dataset contains 13 classes:

| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | NON-ANNOTATED PIXELS | Pixels without annotation |
| 1 | TUMOR | Tumor tissue |
| 2 | TUMOR_STROMA | Tumor stroma |
| 3 | NECROTIC_DEBRIS | Necrotic debris (including hornification) |
| 4 | MUCIN | Mucin |
| 5 | BENIGN_LUNG | Benign lung tissue |
| 6 | BENIGN_CONNECTIVE_TISSUE | Benign connective tissue (stroma, fat, nerves, muscle, vessels) |
| 7 | BLEEDING/BLOOD | Bleeding/Blood |
| 8 | BRONCHIAL_MUCOSA | Bronchial mucosa |
| 9 | CARTILAGE | Cartilage |
| 10 | PERIBRONCHIAL_GLANDS | Peribronchial glands |
| 11 | INFLAMMATORY_INFILTRATE | Inflammatory infiltrate (lymphocytic predominant) |
| 12 | BACKGROUND | Background |

### Dataset Statistics

- **Total samples**: 2000 image-mask pairs
- **Image size**: 512×512 pixels
- **Image format**: JPG (images), PNG (masks)
- **Default split**: 80% train (1600), 20% val (400)

## 🔧 Key Features

### Balanced Sampling (`dataset_v2.py`)

The dataset loader implements advanced techniques to handle class imbalance:

- **Class Frequency Analysis**: Calculates global pixel frequencies for each class
- **Dominant Class Indexing**: Groups patches by their dominant tissue type
- **Balanced Batch Construction**: Creates batches with balanced class representation
- **Oversampling**: Duplicates rare class samples to match target counts
- **Custom Class Weights**: Computes weights using median, inverse, or sklearn methods

### Data Augmentation

Training includes rich augmentation pipeline:
- Random rotations (90°)
- Horizontal/vertical flips
- Random brightness/contrast adjustments
- Random gamma correction
- HSV color space adjustments
- Gaussian noise injection
- JPEG compression artifacts

### Supported Models

The training script supports multiple state-of-the-art architectures:

1. **U-Net** - Classic encoder-decoder architecture
2. **U-Net++** - Nested U-Net with dense skip connections
3. **DeepLabV3+** - Atrous convolutions with encoder-decoder

### Supported Encoders

Multiple pretrained backbones available:
- ResNet family (resnet50, etc.)
- EfficientNet family (timm-efficientnet-b0/b1/b2/b3)
- All encoders from `timm` library

### Loss Functions

Multiple loss functions for handling class imbalance:
- **CE (Cross Entropy)**: Weighted cross-entropy with class weights
- **Dice Loss**: Soft Dice coefficient loss
- **Focal Loss**: Focuses on hard examples
- **Lovasz Loss**: Lovasz-Softmax loss
- **Custom combinations**: Edge-aware, boundary-aware losses

## 📈 Monitoring Training

During training, you'll see:
```
Epoch: 0
train: 100%|████████████| 200/200 [01:30<00:00,  2.22it/s, CrossEntropyLoss - 0.453, iou_score - 0.721]
valid: 100%|████████████| 400/400 [00:25<00:00, 15.87it/s, CrossEntropyLoss - 0.389, iou_score - 0.756]
```

Metrics include:
- **Loss**: Current loss value
- **IoU (Intersection over Union)**: Segmentation accuracy metric
- **F-score**: Dice coefficient
- **Accuracy**: Pixel-wise accuracy

## 💾 Model Checkpoints

Model checkpoints are saved after each epoch:
```
model_E01.pth
model_E02.pth
...
model_E45.pth
```

Each checkpoint contains the complete model (architecture + weights) and can be loaded directly:
```python
import torch
model = torch.load('model_E45.pth')
```

## ⚙️ Advanced Configuration

### Adjusting Class Weights

If using weighted CE loss, you can manually adjust class weights in `train_script.py`:

```python
# Line ~73
CLASS_WEIGHTS = [
    0,    # Class 0: ignored
    2.0,  # Class 1: TUMOR (increase weight for rare class)
    1.5,  # Class 2: TUMOR_STROMA
    1.0,  # Class 3: NECROTIC_DEBRIS
    # ... etc
]
```

Or let the script compute them automatically from data:
```python
train_balanced_dataset.print_info()  # Shows computed weights
```

### Learning Rate Scheduling

The script uses manual learning rate decay:
```python
LR1 = 0.0005  # Initial learning rate
LR_DECOY = [5e-5, 5e-6, 5e-7, ...]  # LR values at decay points
EPOCH_DECOY = [8, 12, 16, ...]       # Epochs to apply decay
```

### Batch Size and Workers

Adjust based on your GPU memory:
```python
B_S_TRAIN = 8  # Batch size (in balanced batch construction)
WORKERS_TRAIN = 4  # Number of CPU workers for data loading
```

## 🐛 Troubleshooting

### Out of Memory (OOM)

If you encounter GPU OOM errors:
1. Reduce batch size in `construct_balanced_batches(batch_size=...)`
2. Use a smaller encoder (e.g., efficientnet-b0 instead of b3)
3. Reduce image size (requires re-extracting patches)

### Slow Training

If training is too slow:
1. Increase `WORKERS_TRAIN` to use more CPU cores
2. Use a faster encoder (check speed comparison in script comments)
3. Enable `torch.backends.cudnn.benchmark = True` (already enabled)

### Class Imbalance Issues

If model ignores rare classes:
1. Enable oversampling: `OVERSAMPLE_FLAG = True`
2. Increase class weights for rare classes
3. Use Focal Loss or Dice Loss instead of CE
4. Check class distribution with `train_balanced_dataset.print_info()`

## 📚 Additional Resources

- **`README_prepare_dataset.md`**: Comprehensive dataset preparation guide
- **`QUICKSTART_CN.md`**: Chinese quick start guide
- **Original paper**: (See main project README)
- **segmentation_models_pytorch**: https://github.com/qubvel/segmentation_models.pytorch

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review error messages and stack traces
3. Verify dataset integrity with `verify_dataset.py`
4. Ensure all dependencies are installed

## 📝 Citation

If you use this code in your research, please cite the original paper (see main project README).

---

**Last Updated**: 2024  
**Compatible with**: Python 3.6+, PyTorch 1.10+, segmentation_models_pytorch 0.3.1+