"""
碎片特征编码模块：将 Fragment 编码为 128 维 embedding，用于索引库匹配。

使用 MobileNetV3-Small 作为 backbone，输出 L2 归一化 embedding。
支持 M1 Pro MPS 加速。
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class FragmentEmbedding:
    """碎片的向量表示"""
    track_id: int
    fragment_id: int
    embedding: np.ndarray          # 128 维，L2 归一化
    visible_ratio: float           # 原始碎片的可见比例
    texture_descriptor: np.ndarray   # LBP 纹理描述子（辅助）
    dominant_colors: List            # 主色调（辅助）


class FragmentEncoder:
    """
    碎片特征编码器。

    基于 torchvision 的 MobileNetV3-Small，去掉分类头，
    输出 128 维 embedding。
    """

    def __init__(self, device: Optional[str] = None):
        """
        Args:
            device: 'mps', 'cpu', 或 None（自动）
        """
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
                print("[Encoder] Using MPS")
            else:
                device = "cpu"
                print("[Encoder] Using CPU")
        self.device = torch.device(device)

        # 加载 MobileNetV3-Small
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.backbone = mobilenet_v3_small(weights=weights)

        # 修改分类头：576 -> 128
        # MobileNetV3-Small 的 features 输出 576 维（不是 960，960 是 Large 的）
        self.backbone.classifier = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )

        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()

        # 预处理
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 预热
        dummy = torch.zeros(1, 3, 224, 224).to(self.device)
        with torch.no_grad():
            _ = self.backbone(dummy)
        print("[Encoder] Warmup done")

    def encode(self, fragment) -> FragmentEmbedding:
        """
        编码单个 Fragment。

        Args:
            fragment: MaskProcessor 输出的 Fragment

        Returns:
            FragmentEmbedding
        """
        img = fragment.image  # BGR, 224x224
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 用 cv2 转换，避免负 stride

        # 转 tensor
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = self.backbone(tensor)

        # L2 归一化
        feat_np = feat.cpu().numpy().flatten()
        feat_np = feat_np / (np.linalg.norm(feat_np) + 1e-8)

        return FragmentEmbedding(
            track_id=fragment.track_id,
            fragment_id=fragment.fragment_id,
            embedding=feat_np.astype(np.float32),
            visible_ratio=fragment.visible_ratio,
            texture_descriptor=fragment.texture_descriptor,
            dominant_colors=fragment.dominant_colors,
        )

    def encode_batch(self, fragments: List) -> List[FragmentEmbedding]:
        """批量编码（效率更高）"""
        if len(fragments) == 0:
            return []

        tensors = []
        for frag in fragments:
            img_rgb = cv2.cvtColor(frag.image, cv2.COLOR_BGR2RGB)
            t = self.transform(img_rgb)
            tensors.append(t)

        batch = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            feats = self.backbone(batch)

        feats_np = feats.cpu().numpy()
        # L2 归一化
        norms = np.linalg.norm(feats_np, axis=1, keepdims=True) + 1e-8
        feats_np = feats_np / norms

        results = []
        for i, frag in enumerate(fragments):
            results.append(FragmentEmbedding(
                track_id=frag.track_id,
                fragment_id=frag.fragment_id,
                embedding=feats_np[i].astype(np.float32),
                visible_ratio=frag.visible_ratio,
                texture_descriptor=frag.texture_descriptor,
                dominant_colors=frag.dominant_colors,
            ))
        return results
