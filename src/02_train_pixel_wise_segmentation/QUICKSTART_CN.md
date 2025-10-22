# 快速入门指南 - 数据集准备

## 🚀 一键运行

在 `02_train_pixel_wise_segmentation` 目录下执行：

```bash
bash run_prepare_dataset.sh
```

或者直接运行 Python 脚本：

```bash
python3 prepare_dataset.py
```

## 📋 前提条件

1. ✅ 已下载 `UKK_L1_SEGM` 数据集到 `data/raw/` 目录
2. ✅ 已安装 Python 3.6+
3. ✅ 已安装 `tqdm` 包（可选，用于显示进度条）

如果没有安装 tqdm：
```bash
pip install tqdm
```

## 📁 输出结果

脚本会在 `data/processed/UKK_L1_SEGM/` 创建以下结构：

```
UKK_L1_SEGM/
├── train/
│   ├── image/          # 1600 张训练图像
│   └── mask/           # 1600 张训练掩码
├── val/
│   ├── image/          # 400 张验证图像
│   └── mask/           # 400 张验证掩码
├── train_files.txt     # 训练文件列表
├── val_files.txt       # 验证文件列表
└── dataset_info.txt    # 数据集信息摘要
```

## ⚙️ 配置选项

如果需要修改配置，编辑 `prepare_dataset.py` 文件的顶部：

```python
# 训练集比例（0.8 = 80% 训练，20% 验证）
TRAIN_RATIO = 0.8

# 随机种子（保证可复现）
RANDOM_SEED = 42

# 是否复制文件（True）或使用符号链接（False）
COPY_FILES = True
```

## 🔧 配置训练脚本

数据准备完成后，修改 `train_script.py`：

```python
# 找到这一行（第 52 行左右）
DATA_DIR = '/path/to/dataset'

# 修改为（使用绝对路径）
DATA_DIR = '/data/h01006/paper_replication/lung_cancer/data/processed/UKK_L1_SEGM'
```

## ▶️ 开始训练

```bash
python3 train_script.py
```

## 💡 提示

- 默认使用 **80/20** 的训练验证划分比例
- 使用固定随机种子 `42` 确保结果可复现
- 如果磁盘空间不足，可设置 `COPY_FILES = False` 使用符号链接
- 脚本会自动验证图像和掩码的对应关系

## ❓ 常见问题

**Q: 提示 "Source image directory not found"**  
A: 请确认 `UKK_L1_SEGM` 数据集在 `data/raw/` 目录下

**Q: 如何更改训练/验证比例？**  
A: 修改 `TRAIN_RATIO` 参数，例如 `0.9` 表示 90% 训练

**Q: 运行后在哪里查看结果？**  
A: 查看 `data/processed/UKK_L1_SEGM/dataset_info.txt`

**Q: 如何确认数据准备正确？**  
A: 运行以下命令检查文件数量：
```bash
ls data/processed/UKK_L1_SEGM/train/image/ | wc -l  # 应该是 1600
ls data/processed/UKK_L1_SEGM/val/image/ | wc -l    # 应该是 400
```

## 📚 更多信息

详细文档请参考 `README_prepare_dataset.md`
