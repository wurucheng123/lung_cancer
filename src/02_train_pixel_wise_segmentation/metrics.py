import torch
import torch.nn as nn
import torch.nn.functional as F


def _logits_to_onehot(y_pred: torch.Tensor, num_classes: int) -> torch.Tensor:
    # y_pred: [B, C, H, W] (logits or probabilities)
    labels = torch.argmax(y_pred, dim=1)  # [B, H, W]
    onehot = (
        F.one_hot(labels.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    )  # [B, C, H, W]
    return onehot


def _labels_to_onehot(y_true: torch.Tensor, num_classes: int) -> torch.Tensor:
    # y_true: [B, H, W] (long)
    onehot = (
        F.one_hot(y_true.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
    )  # [B, C, H, W]
    return onehot


class SafeMulticlassIoU(nn.Module):
    __name__ = "iou_score"

    def __init__(self, num_classes: int, ignore_index: int = None, eps: float = 1e-7):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # 统一到 one-hot 形状 [B, C, H, W]
        pr = _logits_to_onehot(y_pred, self.num_classes)
        gt = _labels_to_onehot(y_true, self.num_classes)

        # 忽略某个类别（比如 0：未标注）
        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            pr[:, self.ignore_index] = 0
            gt[:, self.ignore_index] = 0

        # 计算 per-class IoU，然后对有效类平均
        intersection = (pr * gt).sum(dim=(0, 2, 3))
        union = (pr + gt - pr * gt).sum(dim=(0, 2, 3)) + self.eps
        iou_per_class = (intersection + self.eps) / union

        valid = torch.ones(
            self.num_classes, dtype=torch.bool, device=iou_per_class.device
        )
        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            valid[self.ignore_index] = False

        return iou_per_class[valid].mean()


class SafeMulticlassFscore(nn.Module):
    __name__ = "fscore"

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = None,
        beta: float = 1.0,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.beta = beta
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        pr = _logits_to_onehot(y_pred, self.num_classes).clamp(0, 1)  # [B, C, H, W]
        gt = _labels_to_onehot(y_true, self.num_classes).clamp(0, 1)  # [B, C, H, W]

        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            pr[:, self.ignore_index] = 0
            gt[:, self.ignore_index] = 0

        tp = (pr * gt).sum(dim=(0, 2, 3))
        fp = (pr * (1 - gt)).sum(dim=(0, 2, 3))
        fn = ((1 - pr) * gt).sum(dim=(0, 2, 3))

        beta2 = self.beta**2
        num = (1 + beta2) * tp
        den = (1 + beta2) * tp + beta2 * fn + fp + self.eps
        f_per_class = (num + self.eps) / den

        valid = torch.ones(
            self.num_classes, dtype=torch.bool, device=f_per_class.device
        )
        if self.ignore_index is not None and 0 <= self.ignore_index < self.num_classes:
            valid[self.ignore_index] = False

        return f_per_class[valid].mean()


class SafeMulticlassAccuracy(nn.Module):
    __name__ = "accuracy"

    def __init__(self, ignore_index: int = None):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # y_pred -> labels
        pred_labels = torch.argmax(y_pred, dim=1)  # [B, H, W]
        true_labels = y_true.long()  # [B, H, W]

        if self.ignore_index is None:
            correct = pred_labels == true_labels
            total = torch.numel(true_labels)
        else:
            valid_mask = true_labels != self.ignore_index
            correct = (pred_labels == true_labels) & valid_mask
            total = valid_mask.sum().clamp_min(1)

        return correct.sum().float() / total.float()
