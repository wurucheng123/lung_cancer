# 使用示例 - 完整工作流程

本文档提供了从数据准备到模型训练的完整示例。

## 📋 目录

1. [环境准备](#环境准备)
2. [数据准备](#数据准备)
3. [数据验证](#数据验证)
4. [配置训练](#配置训练)
5. [开始训练](#开始训练)
6. [监控和调试](#监控和调试)

---

## 环境准备

### 1. 检查 Python 环境

```bash
python3 --version
# 应该是 Python 3.6 或更高版本
```

### 2. 安装必要的包

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations
pip install opencv-python
pip install pillow
pip install tqdm
pip install scikit-learn
pip install pytorch-toolbelt
```

### 3. 验证安装

```bash
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import segmentation_models_pytorch as smp; print(f'SMP: {smp.__version__}')"
python3 -c "from PIL import Image; print('PIL OK')"
```

---

## 数据准备

### 步骤 1: 确认原始数据

```bash
# 检查 UKK_L1_SEGM 数据集是否存在
ls ../../data/raw/UKK_L1_SEGM/

# 应该看到:
# image/  mask/  classes.txt  image.zip  mask.zip
```

### 步骤 2: 运行数据准备脚本

```bash
# 方法 1: 使用 shell 脚本（推荐）
bash run_prepare_dataset.sh

# 方法 2: 直接运行 Python 脚本
python3 prepare_dataset.py
```

### 步骤 3: 查看准备结果

```bash
# 查看数据集信息
cat ../../data/processed/UKK_L1_SEGM/dataset_info.txt

# 检查文件数量
echo "训练集图像数量:"
ls ../../data/processed/UKK_L1_SEGM/train/image/ | wc -l
echo "训练集掩码数量:"
ls ../../data/processed/UKK_L1_SEGM/train/mask/ | wc -l
echo "验证集图像数量:"
ls ../../data/processed/UKK_L1_SEGM/val/image/ | wc -l
echo "验证集掩码数量:"
ls ../../data/processed/UKK_L1_SEGM/val/mask/ | wc -l
```

**预期输出:**
```
训练集图像数量: 1600
训练集掩码数量: 1600
验证集图像数量: 400
验证集掩码数量: 400
```

---

## 数据验证

运行验证脚本确保数据正确:

```bash
python3 verify_dataset.py
```

**预期输出:**
```
================================================================================
DATASET VERIFICATION SCRIPT
================================================================================

Dataset directory: /path/to/lung_cancer/data/processed/UKK_L1_SEGM

================================================================================
1. Checking Directory Structure
================================================================================
✓ train/image         exists
✓ train/mask          exists
✓ val/image           exists
✓ val/mask            exists

================================================================================
2. Checking File Counts and Matching
================================================================================

TRAIN set:
  Images: 1600
  Masks:  1600
  ✓ All images have corresponding masks

VAL set:
  Images: 400
  Masks:  400
  ✓ All images have corresponding masks

[... 更多检查项 ...]

================================================================================
VERIFICATION SUMMARY
================================================================================
Directory Structure      : ✓ PASS
File Counts             : ✓ PASS
Image Sizes             : ✓ PASS
Mask Values             : ✓ PASS
Data Integrity          : ✓ PASS

================================================================================
✓ ALL CHECKS PASSED!
================================================================================

Your dataset is ready for training.
```

---

## 配置训练

### 编辑 train_script.py

打开 `train_script.py` 并修改以下关键参数:

```python
# ============ 必须修改的参数 ============

# 1. 数据集路径（使用绝对路径）
DATA_DIR = '/data/h01006/paper_replication/lung_cancer/data/processed/UKK_L1_SEGM'

# 2. 模型保存路径
MODEL_SAVE_NAME = '/data/h01006/paper_replication/lung_cancer/models/unetpp_effb0_E'

# 3. 类别数量（UKK_L1_SEGM 有 13 个类别，包括类别 0）
CLASSES = 13

# ============ 可选修改的参数 ============

# 4. 网络架构
NET = 'unet++'  # 选项: 'unet', 'deeplabv3plus', 'unet++'

# 5. 编码器（骨干网络）
ENCODER = 'timm-efficientnet-b0'  # 轻量级，适合快速实验

# 6. 训练轮数
N_EPOCHS = 45

# 7. 批次大小（在 get_oversampled_batches 调用中设置）
# 找到这一行（约第 154 行）:
batches = train_balanced_dataset.get_oversampled_batches(
    batch_size=8,  # <-- 根据 GPU 内存调整（4, 8, 16 等）
    ...
)

# 8. 损失函数
LOSS = 'CE'  # 选项: 'CE', 'Dice', 'Focal', 'Lovasz'

# 9. 初始学习率
LR1 = 0.0005

# 10. 类别权重（如果使用 CE 损失）
CLASS_WEIGHTS = [
    0,    # Class 0: NON-ANNOTATED (ignored)
    1.0,  # Class 1: TUMOR
    1.0,  # Class 2: TUMOR_STROMA
    1.0,  # Class 3: NECROTIC_DEBRIS
    1.0,  # Class 4: MUCIN
    1.0,  # Class 5: BENIGN_LUNG
    1.0,  # Class 6: BENIGN_CONNECTIVE_TISSUE
    1.0,  # Class 7: BLEEDING/BLOOD
    1.0,  # Class 8: BRONCHIAL_MUCOSA
    1.0,  # Class 9: CARTILAGE
    1.0,  # Class 10: PERIBRONCHIAL_GLANDS
    1.0,  # Class 11: INFLAMMATORY_INFILTRATE
    1.0,  # Class 12: BACKGROUND
]
```

### 创建模型保存目录

```bash
mkdir -p /data/h01006/paper_replication/lung_cancer/models
```

---

## 开始训练

### 基本训练命令

```bash
# 在前台运行（适合调试）
python3 train_script.py

# 在后台运行并保存日志
nohup python3 train_script.py > training.log 2>&1 &

# 实时查看日志
tail -f training.log
```

### 训练输出示例

```
================================================================================
UKK_L1_SEGM Dataset Preparation
================================================================================

Number of images in dataset:  1600
Start calculation of global frequencies...
Processing masks: 100%|████████████████| 1600/1600 [00:15<00:00, 103.45it/s]

Global frequencies:  {0: 45231890, 1: 12450123, 2: 8932145, ...}
Global weights ( method = median ) [0, 2.15, 1.87, 1.45, ...]

ORIGINAL DATASET STRUCTURE:
Class 1 has 523 dominant class patches.
Class 2 has 387 dominant class patches.
Class 3 has 156 dominant class patches.
...

Start forming balanced batches ..
Shuffling batches ..

Epoch: 0
train: 100%|████████| 200/200 [01:45<00:00, 1.90it/s, CrossEntropyLoss - 0.523, iou_score - 0.645]
valid: 100%|████████| 400/400 [00:28<00:00, 14.12it/s, CrossEntropyLoss - 0.467, iou_score - 0.698]
Model saved!

Epoch: 1
train: 100%|████████| 200/200 [01:43<00:00, 1.93it/s, CrossEntropyLoss - 0.421, iou_score - 0.712]
valid: 100%|████████| 400/400 [00:27<00:00, 14.45it/s, CrossEntropyLoss - 0.398, iou_score - 0.735]
Model saved!

...

Epoch: 44
train: 100%|████████| 200/200 [01:42<00:00, 1.95it/s, CrossEntropyLoss - 0.287, iou_score - 0.823]
valid: 100%|████████| 400/400 [00:27<00:00, 14.67it/s, CrossEntropyLoss - 0.301, iou_score - 0.812]
Model saved!
```

---

## 监控和调试

### 监控 GPU 使用情况

```bash
# 实时监控 GPU
watch -n 1 nvidia-smi

# 或使用 gpustat（如果已安装）
watch -n 1 gpustat
```

### 检查训练进度

```bash
# 查看最新的日志
tail -n 50 training.log

# 实时跟踪日志
tail -f training.log

# 搜索特定 epoch 的结果
grep "Epoch: 10" training.log
```

### 检查保存的模型

```bash
# 列出所有保存的检查点
ls -lh /data/h01006/paper_replication/lung_cancer/models/

# 应该看到:
# unetpp_effb0_E01.pth
# unetpp_effb0_E02.pth
# ...
# unetpp_effb0_E45.pth
```

### 常见问题排查

#### 问题 1: CUDA Out of Memory

**错误信息:**
```
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**解决方法:**
```python
# 在 train_script.py 中减小批次大小
batches = train_balanced_dataset.get_oversampled_batches(
    batch_size=4,  # 从 8 减到 4
    ...
)
```

#### 问题 2: 找不到数据集

**错误信息:**
```
FileNotFoundError: [Errno 2] No such file or directory: '/path/to/dataset/train/image'
```

**解决方法:**
1. 检查 `DATA_DIR` 路径是否正确
2. 确认数据准备脚本已经成功运行
3. 使用绝对路径而不是相对路径

#### 问题 3: 模型对某些类别预测很差

**解决方法:**
1. 增加稀有类别的权重:
```python
CLASS_WEIGHTS = [
    0,    # Class 0: ignored
    3.0,  # Class 1: 增加稀有类别的权重
    2.5,  # Class 2: 增加稀有类别的权重
    1.0,  # Class 3
    ...
]
```

2. 启用过采样:
```python
OVERSAMPLE_FLAG = True
TARGET_FILE_NUMBER_OVERSAMPLE = 500  # 调整为合适的值
```

3. 尝试不同的损失函数:
```python
LOSS = 'Focal'  # 或 'Dice', 'Lovasz'
```

---

## 进阶技巧

### 1. 使用更大的模型

```python
# 更强大但更慢的编码器
ENCODER = 'timm-efficientnet-b3'  # 或 'resnet50'
```

### 2. 自定义学习率衰减

```python
# 修改学习率衰减时间表
EPOCH_DECOY = [10, 20, 30, 40]  # 在这些 epoch 降低学习率
LR_DECOY = [1e-4, 5e-5, 1e-5, 5e-6]  # 对应的学习率值
```

### 3. 调整数据增强强度

编辑 `dataset_v2.py` 中的 `get_training_augmentation()` 函数:

```python
def get_training_augmentation():
    train_transform = [
        albu.RandomRotate90(p=0.5),  # 增加概率
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(p=0.5),
        # ... 调整其他变换的概率
    ]
    return albu.Compose(train_transform)
```

### 4. 保存最佳模型

在训练循环中添加最佳模型跟踪:

```python
best_iou = 0.0
for i in range(0, N_EPOCHS):
    train_logs = train_epoch.run(train_loader)
    valid_logs = valid_epoch.run(valid_loader)
    
    # 保存最佳模型
    if valid_logs['iou_score'] > best_iou:
        best_iou = valid_logs['iou_score']
        torch.save(model, MODEL_SAVE_NAME + '_best.pth')
        print(f'Best model saved! IoU: {best_iou:.4f}')
```

---

## 完整工作流程示例

以下是一个完整的从头到尾的命令序列:

```bash
# 1. 进入工作目录
cd /data/h01006/paper_replication/lung_cancer/src/02_train_pixel_wise_segmentation

# 2. 准备数据集
python3 prepare_dataset.py

# 3. 验证数据集
python3 verify_dataset.py

# 4. 编辑训练配置
nano train_script.py
# (修改 DATA_DIR, MODEL_SAVE_NAME, CLASSES 等)

# 5. 创建模型保存目录
mkdir -p ../../models

# 6. 开始训练（后台运行）
nohup python3 train_script.py > training_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 7. 记录进程 ID
echo $! > train.pid

# 8. 监控训练
tail -f training_*.log

# 9. 检查 GPU 使用
watch -n 1 nvidia-smi

# 10. 训练完成后，检查模型
ls -lh ../../models/
```

---

## 下一步

训练完成后，您可以:

1. **评估模型**: 使用 `03_patch_level_validation_testing` 中的脚本
2. **WSI 推理**: 使用 `04_WSI_inference` 在完整切片上进行推理
3. **可视化结果**: 查看预测结果和真实标签的对比
4. **调优模型**: 基于验证结果调整超参数并重新训练

---

**提示**: 第一次训练建议使用较小的 epoch 数（如 10-15）来快速验证流程，然后再进行完整训练。

**祝训练顺利！** 🚀