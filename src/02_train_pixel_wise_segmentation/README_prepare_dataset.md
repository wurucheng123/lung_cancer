# 数据集准备脚本使用说明

## 概述

`prepare_dataset.py` 脚本用于将 `UKK_L1_SEGM` 原始数据集划分为训练集和验证集，并组织成 `train_script.py` 所需的目录结构。

## 功能特性

- ✅ 自动将数据集划分为训练集和验证集（默认 80/20 比例）
- ✅ 验证图像和掩码的一一对应关系
- ✅ 支持可复现的随机划分（通过设置随机种子）
- ✅ 支持文件复制或创建符号链接（节省磁盘空间）
- ✅ 生成数据集划分记录文件
- ✅ 显示详细的处理进度

## 输出目录结构

```
data/processed/UKK_L1_SEGM/
├── train/
│   ├── image/          # 训练集图像（.jpg）
│   └── mask/           # 训练集掩码（.png）
├── val/
│   ├── image/          # 验证集图像（.jpg）
│   └── mask/           # 验证集掩码（.png）
├── train_files.txt     # 训练集文件列表
├── val_files.txt       # 验证集文件列表
└── dataset_info.txt    # 数据集划分摘要信息
```

## 使用方法

### 1. 基本使用

在 `02_train_pixel_wise_segmentation` 目录下运行：

```bash
python prepare_dataset.py
```

### 2. 自定义配置

您可以修改脚本开头的配置参数：

```python
# 源数据目录
SOURCE_DIR = "../../data/raw/UKK_L1_SEGM"

# 输出目录
OUTPUT_DIR = "../../data/processed/UKK_L1_SEGM"

# 训练集比例（0.8 表示 80% 训练，20% 验证）
TRAIN_RATIO = 0.8

# 随机种子（用于可复现的数据划分）
RANDOM_SEED = 42

# 是否复制文件（True）或创建符号链接（False）
# 符号链接节省磁盘空间，但可能在某些系统上不可用
COPY_FILES = True
```

### 3. 运行完整流程示例

```bash
# 1. 进入脚本所在目录
cd lung_cancer/src/02_train_pixel_wise_segmentation

# 2. 运行数据准备脚本
python prepare_dataset.py

# 3. 查看生成的摘要信息
cat ../../data/processed/UKK_L1_SEGM/dataset_info.txt

# 4. 修改 train_script.py 中的 DATA_DIR 参数
# DATA_DIR = '/absolute/path/to/lung_cancer/data/processed/UKK_L1_SEGM'

# 5. 开始训练
python train_script.py
```

## 脚本输出示例

```
================================================================================
UKK_L1_SEGM Dataset Preparation Script
================================================================================

Source directory: /path/to/lung_cancer/data/raw/UKK_L1_SEGM
Output directory: /path/to/lung_cancer/data/processed/UKK_L1_SEGM
Train ratio: 80.0%
Random seed: 42
Copy files: True

Total images found: 2000

Verifying image-mask pairs...
Checking files: 100%|████████████████████| 2000/2000 [00:02<00:00, 987.65it/s]

Valid image-mask pairs: 2000

Train set: 1600 samples (80.0%)
Validation set: 400 samples (20.0%)

Creating output directory structure...
  Created: /path/to/output/train/image
  Created: /path/to/output/train/mask
  Created: /path/to/output/val/image
  Created: /path/to/output/val/mask

Processing train set...
Copying train: 100%|████████████████████| 1600/1600 [00:15<00:00, 103.45it/s]

Processing validation set...
Copying validation: 100%|████████████████| 400/400 [00:03<00:00, 105.23it/s]

Saving file lists...
  Train list saved to: .../train_files.txt
  Validation list saved to: .../val_files.txt
  Summary saved to: .../dataset_info.txt

================================================================================
Dataset preparation completed successfully!
================================================================================

You can now use this path in train_script.py:
  DATA_DIR = '/path/to/lung_cancer/data/processed/UKK_L1_SEGM'
```

## 注意事项

1. **磁盘空间**: 如果使用 `COPY_FILES = True`，确保您有足够的磁盘空间（大约需要原始数据集大小的额外空间）。

2. **符号链接**: 如果您想节省磁盘空间，可以设置 `COPY_FILES = False` 来创建符号链接，但请注意：
   - 符号链接在 Windows 上可能需要管理员权限
   - 如果移动或删除原始数据，符号链接将失效

3. **数据完整性**: 脚本会自动验证每个图像是否有对应的掩码文件。如果发现不匹配，会在输出中显示警告。

4. **可复现性**: 通过固定 `RANDOM_SEED`，您可以确保每次运行脚本都产生相同的训练/验证划分。

5. **路径配置**: 运行脚本后，记得将生成的输出路径更新到 `train_script.py` 的 `DATA_DIR` 参数中。

## 验证数据集

运行脚本后，您可以通过以下方式验证数据集：

```bash
# 检查文件数量
ls -l ../../data/processed/UKK_L1_SEGM/train/image/ | wc -l
ls -l ../../data/processed/UKK_L1_SEGM/train/mask/ | wc -l
ls -l ../../data/processed/UKK_L1_SEGM/val/image/ | wc -l
ls -l ../../data/processed/UKK_L1_SEGM/val/mask/ | wc -l

# 查看数据集摘要
cat ../../data/processed/UKK_L1_SEGM/dataset_info.txt
```

## 常见问题

**Q: 脚本报错 "Source image directory not found"**  
A: 请确保 `UKK_L1_SEGM` 数据集已经下载到 `data/raw/` 目录下。

**Q: 如何更改训练/验证划分比例？**  
A: 修改脚本中的 `TRAIN_RATIO` 参数。例如，设置为 `0.9` 表示 90% 训练，10% 验证。

**Q: 我想使用不同的随机划分**  
A: 修改 `RANDOM_SEED` 参数为不同的值，每个不同的种子值会产生不同的划分结果。

**Q: 可以手动指定哪些文件用于训练/验证吗？**  
A: 可以。脚本会生成 `train_files.txt` 和 `val_files.txt`。您可以手动编辑这些文件，然后修改脚本从这些文件中读取文件列表，而不是随机划分。

## 后续步骤

数据准备完成后，您可以：

1. 检查 `dataset_info.txt` 确认划分结果
2. 更新 `train_script.py` 中的配置参数
3. 根据您的硬件调整批次大小等训练参数
4. 开始模型训练

---

**作者**: 自动生成  
**版本**: 1.0  
**最后更新**: 2024