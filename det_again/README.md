# det_again — 多模型检测库

本目录包含从远程服务器同步的 6 个智能货柜分割模型，用于对比、 ensemble 和自动选型。

## 模型清单

| 目录 | 原始实验名 | 类型 | 大小 | 定位 | 说明 |
|------|-----------|------|------|------|------|
| `modelA/` | exp_smartcabinet_full_yolo11s_score70 | YOLO11s-seg | ~20 MB | **Best** | 最高分模型，首选 |
| `modelB/` | exp_smartcabinet_full | YOLO11s-seg | ~20 MB | Good | 均衡质量 |
| `modelCC/` | yolo11s_sam3 | YOLO11s-seg | ~20 MB | Good | SAM 增强训练 |
| `modelDD/` | yolo11s_sam3_720only | YOLO11s-seg | ~20 MB | Good | 专为 720p 输入优化 |
| `modelEE/` | exp_yolo11n_smartcabinet_full | YOLO11n-seg | ~6 MB | Fast | 超轻量，速度优先 |
| `modelFF/` | exp_yolov5s_smartcabinet_full | YOLOv5s-seg | ~60 MB | Legacy | YOLOv5 原生，需兼容模式 |

## 使用建议

1. **日常推理**：直接用 `modelA`（best.pt），质量最高。
2. **速度敏感场景**（边缘设备、高并发）：用 `modelEE`（YOLO11n），速度约快 3-4 倍。
3. **输入固定为 720p**：可尝试 `modelDD`，可能对 720p 有额外优化。
4. **追求极限召回/精度**：使用 **Ensemble**（modelA + modelB + modelCC），通过 NMS 融合多模型结果。
5. **YOLOv5 兼容**：`modelFF` 为原生 YOLOv5 格式，不能直接用 `ultralytics.YOLO()` 加载，需走 `torch.hub` 或 yolov5 仓库。

## 快速测试

```bash
# 单模型测试
cd /Users/wangxin/Documents/kimi/Workspaces/智能货柜全生命周期流程设计
uv run python compare_models.py --video Test_Videos/SW0031426050600032727617/SW0031426050600032727617_0.mp4 --models modelA,modelB,modelCC

# Ensemble 测试
uv run python compare_models.py --video ... --ensemble modelA,modelB,modelCC
```
