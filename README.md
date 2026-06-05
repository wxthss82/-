# Smart Cabinet Vision

智能货柜纯视觉方案：门缝关键帧分割 + 碎片特征匹配。

## 核心设计

- **时机判断**：轻量 CPU 算法计算帧质量分，只在局部峰值帧触发 YOLO-seg
- **Mask 处理**：YOLO11s-seg 提取商品 mask，剔除手部遮挡，拆分"被手分割"的歧义区域
- **碎片编码**：MobileNetV3-Small 编码为 128 维 embedding
- **索引匹配**：50 SKU 碎片库，余弦相似度 Top-K 检索

## 项目结构

```
.
├── pyproject.toml          # uv 依赖管理
├── demo.py                 # 入口脚本
├── src/
│   ├── timing.py           # 时机判断（何时跑 seg）
│   ├── segmentor.py        # YOLO11s-seg 推理（MPS 加速）
│   ├── mask_processor.py   # Mask 处理 + 手部剔除 + 碎片拆分
│   ├── feature_encoder.py  # 碎片特征编码（MobileNetV3）
│   ├── matcher.py          # 碎片索引库 + Top-K 匹配
│   └── pipeline.py         # 完整 Pipeline
├── models/                 # 放 yolo11s-seg.pt
├── data/                   # 放测试视频
└── index.json              # 碎片索引库（生成后）
```

## 快速开始

### 1. 安装依赖（uv）

```bash
cd /Users/wangxin/Documents/Kimi/Workspaces/智能货柜全生命周期流程设计
uv sync
```

### 2. 准备模型和视频

```bash
mkdir -p models data
# 把你的 yolo11s-seg.pt 放到 models/
# 把测试视频放到 data/test.mp4
```

### 3. 运行 Demo

```bash
# 纯事件提取（无可视化，最快）
uv run python demo.py \
  --model models/yolo11s-seg.pt \
  --video data/test.mp4 \
  --device mps

# 带可视化输出（生成 output_vis.mp4）
uv run python demo.py \
  --model models/yolo11s-seg.pt \
  --video data/test.mp4 \
  --device mps \
  --vis
```

### 4. 构建碎片索引库

```bash
# TODO: 提供 index_builder.py 脚本
# 为每个 SKU 采集 15-30 个碎片，生成 index.json
```

## 关键参数调优

### 时机判断（timing.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `roi` | `(0, 24, 1280, 672)` | 裁掉上下 24px 后的检测区域 |
| `window_size` | 15 | 滑动窗口帧数（25fps 下约 600ms） |
| `motion_threshold` | 0.01 | 运动检测阈值（帧差面积占比） |
| `score_threshold` | 0.35 | 触发 seg 的最低质量分 |
| `peak_margin` | 7 | 峰值检测左右比较范围 |

**调优建议**：
- 如果漏检多（商品通过了但没触发 seg）：降低 `score_threshold` 到 0.25
- 如果误触发多（空帧也跑 seg）：提高 `motion_threshold` 到 0.02
- 如果商品通过太快（<200ms）：减小 `window_size` 到 10，`peak_margin` 到 5

### Mask 处理（mask_processor.py）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `target_size` | `(224, 224)` | 输出碎片尺寸 |
| `hand_hsv_range` | 肤色范围 | 手部 HSV 剔除范围 |
| `min_visible_ratio` | 0.05 | 碎片最小可见比例 |

**调优建议**：
- 如果手部误伤商品（把红色包装当手剔了）：收紧 `hand_hsv_range` 的 S/V 范围
- 如果碎片太小被丢弃：降低 `min_visible_ratio` 到 0.03

## M1 Pro 性能预期

| 模块 | 耗时 | 设备 |
|------|------|------|
| 时机判断（帧差+评分） | <2ms | CPU |
| YOLO11s-seg 推理 | 30-50ms | MPS |
| Mask 处理 | 5-10ms | CPU |
| 特征编码（MobileNetV3） | 8-12ms | MPS |
| 索引匹配 | <1ms | CPU |
| **关键帧总耗时** | **~50-80ms** | |

**结论**：M1 Pro 上单关键帧处理约 50-80ms，25fps 视频可以实时处理（非每帧都跑 seg）。

## 碎片索引库构建流程

```python
from src.segmentor import Segmentor
from src.mask_processor import MaskProcessor
from src.feature_encoder import FragmentEncoder
from src.matcher import FragmentIndex, SKUFragment

# 1. 初始化
seg = Segmentor("models/yolo11s-seg.pt", device="mps")
proc = MaskProcessor()
enc = FragmentEncoder(device="mps")
index = FragmentIndex()

# 2. 为每个 SKU 采集碎片
for sku_id, sku_name in sku_list:
    fragments = []
    for frame in capture_sku_passing_through_door(sku_id):  # 你的采集逻辑
        seg_objs = seg.infer(frame)
        for obj in seg_objs:
            frags = proc.split_by_hand(frame, obj)
            for frag in frags:
                emb = enc.encode(frag)
                sku_frag = SKUFragment(
                    sku_id=sku_id,
                    sku_name=sku_name,
                    fragment_idx=len(fragments),
                    embedding=emb.embedding,
                    texture_descriptor=emb.texture_descriptor,
                    dominant_colors=emb.dominant_colors,
                    viewpoint_tag="auto",  # 可手动标注 front/side/occluded
                )
                fragments.append(sku_frag)
    index.add_sku_fragments(sku_id, sku_name, fragments)

# 3. 构建并保存
index.build()
index.save("index.json")
```

## 后续优化方向

1. **跟踪器集成**：接入 DeepSORT / ByteTrack，解决多目标 ID 切换
2. **时序融合**：同一 track 的多个碎片 embedding 做加权平均后再匹配
3. **方向判断**：结合光流和双摄像头时序差，判断拿出/放入
4. **RK3576 部署**：将训练好的 MobileNetV3 转 RKNN INT8，索引库预编译
