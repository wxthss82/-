"""
碎片索引库匹配模块：50 种商品的碎片特征索引 + Top-K 相似度检索。

核心逻辑：
- 每个 SKU 维护多个碎片 embedding（多视角、多遮挡程度）
- 在线检索：余弦相似度（点积，因为已 L2 归一化）
- 输出：Top-K 候选 + 综合置信度
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
import json


@dataclass
class SKUFragment:
    """索引库中的单个碎片"""
    sku_id: str
    sku_name: str
    fragment_idx: int
    embedding: np.ndarray          # 128 维，L2 归一化
    texture_descriptor: np.ndarray   # 辅助纹理描述子
    dominant_colors: List            # 辅助主色调
    viewpoint_tag: str = ""         # 视角标签：front/back/side/top/occluded


@dataclass
class MatchResult:
    """单次匹配结果"""
    query_track_id: int
    top1_sku_id: str
    top1_sku_name: str
    top1_score: float              # 余弦相似度
    top2_sku_id: str
    top2_sku_name: str
    top2_score: float
    score_gap: float               # top1 - top2，越大越可信
    all_candidates: List[Tuple[str, str, float]]  # (sku_id, sku_name, score)
    confidence_level: str          # 'high' | 'medium' | 'low'


class FragmentIndex:
    """
    碎片索引库。

    内存结构：
    - sku_map: sku_id -> {name, fragments[]}
    - index_matrix: N x 128 的 float32 矩阵（N = 总碎片数）
    - 支持增量添加新 SKU，无需重建整个库
    """

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.sku_map: Dict[str, Dict] = {}  # sku_id -> {name, fragment_indices}
        self.fragments: List[SKUFragment] = []
        self.index_matrix: Optional[np.ndarray] = None  # N x 128
        self._dirty = False

    def add_sku_fragments(self, sku_id: str, sku_name: str, fragments: List[SKUFragment]):
        """为一个 SKU 添加多个碎片"""
        if sku_id not in self.sku_map:
            self.sku_map[sku_id] = {"name": sku_name, "indices": []}

        start_idx = len(self.fragments)
        for i, frag in enumerate(fragments):
            frag.sku_id = sku_id
            frag.fragment_idx = i
            self.fragments.append(frag)
            self.sku_map[sku_id]["indices"].append(start_idx + i)

        self._dirty = True

    def build(self):
        """构建索引矩阵（增量更新）"""
        if not self._dirty:
            return
        if len(self.fragments) == 0:
            self.index_matrix = None
            return

        self.index_matrix = np.stack([f.embedding for f in self.fragments], axis=0)
        self._dirty = False
        print(f"[Index] Built: {len(self.fragments)} fragments, {len(self.sku_map)} SKUs")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        texture_weight: float = 0.15,
    ) -> MatchResult:
        """
        检索最匹配的 SKU。

        Args:
            query_embedding: 128 维 L2 归一化向量
            top_k: 返回候选数
            texture_weight: 纹理描述子的融合权重

        Returns:
            MatchResult
        """
        if self.index_matrix is None or len(self.fragments) == 0:
            return MatchResult(
                query_track_id=-1,
                top1_sku_id="",
                top1_sku_name="unknown",
                top1_score=0.0,
                top2_sku_id="",
                top2_sku_name="unknown",
                top2_score=0.0,
                score_gap=0.0,
                all_candidates=[],
                confidence_level="low",
            )

        # 1. 余弦相似度 = 点积（因为已 L2 归一化）
        similarities = self.index_matrix @ query_embedding  # shape: (N,)

        # 2. 可选：融合纹理相似度（辅助）
        # 这里简化处理，只用 embedding 相似度
        # 如果需要，可以加上 texture descriptor 的 chi-square 距离

        # 3. 取 Top-K 碎片
        top_indices = np.argpartition(-similarities, min(top_k * 3, len(similarities) - 1))[:top_k * 3]
        top_indices = top_indices[np.argsort(-similarities[top_indices])]

        # 4. 按 SKU 聚合分数（取该 SKU 所有碎片中的最高相似度）
        sku_best_score: Dict[str, float] = {}
        sku_best_frag: Dict[str, int] = {}
        for idx in top_indices:
            frag = self.fragments[idx]
            score = float(similarities[idx])
            if frag.sku_id not in sku_best_score or score > sku_best_score[frag.sku_id]:
                sku_best_score[frag.sku_id] = score
                sku_best_frag[frag.sku_id] = idx

        # 5. 排序，取 Top-K SKU
        sorted_skus = sorted(sku_best_score.items(), key=lambda x: -x[1])

        candidates = []
        for sku_id, score in sorted_skus[:top_k]:
            sku_name = self.sku_map[sku_id]["name"]
            candidates.append((sku_id, sku_name, score))

        # 6. 判断置信度
        if len(candidates) == 0:
            confidence = "low"
        elif len(candidates) == 1:
            confidence = "medium" if candidates[0][2] > 0.7 else "low"
        else:
            gap = candidates[0][2] - candidates[1][2]
            if candidates[0][2] > 0.85 and gap > 0.15:
                confidence = "high"
            elif candidates[0][2] > 0.70 and gap > 0.10:
                confidence = "medium"
            else:
                confidence = "low"

        top1 = candidates[0] if len(candidates) > 0 else ("", "unknown", 0.0)
        top2 = candidates[1] if len(candidates) > 1 else ("", "unknown", 0.0)

        return MatchResult(
            query_track_id=-1,
            top1_sku_id=top1[0],
            top1_sku_name=top1[1],
            top1_score=top1[2],
            top2_sku_id=top2[0],
            top2_sku_name=top2[1],
            top2_score=top2[2],
            score_gap=top1[2] - top2[2],
            all_candidates=candidates,
            confidence_level=confidence,
        )

    def save(self, path: str):
        """保存索引库到磁盘"""
        data = {
            "dim": self.dim,
            "skus": {},
            "fragments": [],
        }
        for sku_id, info in self.sku_map.items():
            data["skus"][sku_id] = info["name"]

        for frag in self.fragments:
            data["fragments"].append({
                "sku_id": frag.sku_id,
                "sku_name": frag.sku_name,
                "fragment_idx": frag.fragment_idx,
                "embedding": frag.embedding.tolist(),
                "texture_descriptor": frag.texture_descriptor.tolist(),
                "dominant_colors": frag.dominant_colors,
                "viewpoint_tag": frag.viewpoint_tag,
            })

        with open(path, "w") as f:
            json.dump(data, f)
        print(f"[Index] Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "FragmentIndex":
        """从磁盘加载索引库"""
        with open(path, "r") as f:
            data = json.load(f)

        index = cls(dim=data.get("dim", 128))

        # 先创建所有 fragment 对象
        frag_list = []
        for fd in data["fragments"]:
            frag = SKUFragment(
                sku_id=fd["sku_id"],
                sku_name=fd["sku_name"],
                fragment_idx=fd["fragment_idx"],
                embedding=np.array(fd["embedding"], dtype=np.float32),
                texture_descriptor=np.array(fd["texture_descriptor"], dtype=np.float32),
                dominant_colors=fd.get("dominant_colors", []),
                viewpoint_tag=fd.get("viewpoint_tag", ""),
            )
            frag_list.append(frag)

        # 按 sku_id 分组添加到索引
        from collections import defaultdict
        sku_frags = defaultdict(list)
        for frag in frag_list:
            sku_frags[frag.sku_id].append(frag)

        for sku_id, frags in sku_frags.items():
            sku_name = data["skus"].get(sku_id, sku_id)
            index.add_sku_fragments(sku_id, sku_name, frags)

        index.build()
        return index
