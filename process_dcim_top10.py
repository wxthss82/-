"""
处理 DCIM 中最长的 10 个订单视频对（_0 顶部 + _1 底部）。

每个订单同时处理两个视角，统计检测情况，保存峰值帧截图。
"""

import sys
import json
import csv
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor


# ------------------------------------------------------------------------------
# 配置：Top 10 最长订单（已预先排序）
# ------------------------------------------------------------------------------
TOP10_ORDERS = [
    ("SW0031426050718140037016", 1988),
    ("SW0031426050702212750423", 1650),
    ("SW0031426050614530413686", 1486),
    ("SW0031426050722515882041", 1463),
    ("SW0031426050623321301403", 1324),
    ("SW0031426050723180514834", 1189),
    ("SW0031426050716272287725", 1178),
    ("SW0031426050800183483477", 1091),
    ("SW0031426050805345645166", 1087),
    ("SW0031426050717081403816", 1061),
]

DCIM_BASE = Path("DCIM/J2_DET_20260602200047_20260602200048/DCIM")
OUTPUT_DIR = Path("output_dcim_top10")
OUTPUT_DIR.mkdir(exist_ok=True)

MODELS = ["modelA", "modelB", "modelEE"]
CONF_THRESHOLD = 0.25


@dataclass
class VideoResult:
    order_id: str
    camera: str          # 'top' or 'bot'
    model: str
    video_path: str
    total_frames: int
    processed_frames: int
    total_dets: int
    avg_dets_per_frame: float
    avg_confidence: float
    avg_mask_iou: float
    peak_frame_idx: int
    peak_frame_dets: int
    peak_frame_conf: float


def save_peak_frame(frame, objs, model_name, order_id, camera, frame_idx, output_dir):
    """保存峰值检测帧截图"""
    vis = frame.copy()
    color = {"modelA": (0, 255, 0), "modelB": (255, 0, 0), "modelEE": (255, 0, 255)}.get(model_name, (0, 255, 0))

    for obj in objs:
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
            contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, color, 2)
        label = f"{obj.confidence:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # 面板
    panel = [
        f"Order: {order_id}",
        f"Cam: {camera}",
        f"Model: {model_name}",
        f"Frame: {frame_idx}",
        f"Dets: {len(objs)}",
    ]
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, 10), (220, 10 + len(panel)*22 + 10), (0,0,0), -1)
    vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)
    for pi, line in enumerate(panel):
        cv2.putText(vis, line, (20, 30 + pi*22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # 缩放保存
    h, w = vis.shape[:2]
    scale = 640 / w
    vis = cv2.resize(vis, (640, int(h*scale)))

    out_name = f"peak_{order_id}_{camera}_{model_name}_f{frame_idx:04d}_{len(objs)}dets.jpg"
    out_path = output_dir / out_name
    cv2.imwrite(str(out_path), vis)
    return out_path


def process_video(video_path, model_name, segmentor, order_id, camera):
    """处理单个视频，返回结果对象"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [Skip] Cannot open: {video_path}")
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_confidences = []
    all_mask_ious = []
    det_counts = []

    best_peak = {
        "frame_idx": -1,
        "dets": 0,
        "conf": 0.0,
        "frame": None,
        "objs": [],
    }

    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        objs = segmentor.infer(frame, model=model_name)
        det_counts.append(len(objs))

        if len(objs) > 0:
            avg_conf = np.mean([o.confidence for o in objs])
            avg_mask = np.mean([o.mask_iou for o in objs])
            all_confidences.extend([o.confidence for o in objs])
            all_mask_ious.extend([o.mask_iou for o in objs])

            # 更新最佳峰值帧（按检测数量优先，再按置信度）
            if len(objs) > best_peak["dets"] or (len(objs) == best_peak["dets"] and avg_conf > best_peak["conf"]):
                best_peak = {
                    "frame_idx": i,
                    "dets": len(objs),
                    "conf": avg_conf,
                    "frame": frame.copy(),
                    "objs": objs,
                }

    cap.release()

    # 保存峰值帧
    if best_peak["frame"] is not None and best_peak["dets"] > 0:
        save_peak_frame(
            best_peak["frame"], best_peak["objs"], model_name,
            order_id, camera, best_peak["frame_idx"], OUTPUT_DIR
        )

    return VideoResult(
        order_id=order_id,
        camera=camera,
        model=model_name,
        video_path=str(video_path),
        total_frames=total,
        processed_frames=total,
        total_dets=sum(det_counts),
        avg_dets_per_frame=round(sum(det_counts) / max(total, 1), 3),
        avg_confidence=round(float(np.mean(all_confidences)), 4) if all_confidences else 0.0,
        avg_mask_iou=round(float(np.mean(all_mask_ious)), 4) if all_mask_ious else 0.0,
        peak_frame_idx=best_peak["frame_idx"],
        peak_frame_dets=best_peak["dets"],
        peak_frame_conf=round(best_peak["conf"], 4),
    )


def main():
    print("=" * 70)
    print("DCIM Top 10 Orders Processing")
    print("=" * 70)

    segmentor = MultiModelSegmentor(device=None, conf_threshold=CONF_THRESHOLD)
    for m in MODELS:
        segmentor.load(m)

    all_results = []

    for rank, (order_id, total_frames) in enumerate(TOP10_ORDERS, 1):
        print(f"\n[{rank}/10] Order: {order_id} (total {total_frames} frames)")

        order_dir = DCIM_BASE / order_id
        video_top = order_dir / f"{order_id}_0.mp4"
        video_bot = order_dir / f"{order_id}_1.mp4"

        for cam, vpath in [("top", video_top), ("bot", video_bot)]:
            if not vpath.exists():
                print(f"  [Skip] {cam}: not found {vpath}")
                continue

            for model_name in MODELS:
                print(f"  -> {cam} + {model_name} ...", end=" ", flush=True)
                result = process_video(vpath, model_name, segmentor, order_id, cam)
                if result:
                    all_results.append(result)
                    print(f"DPF={result.avg_dets_per_frame:.2f} Peak={result.peak_frame_dets}@{result.peak_frame_idx}")

    # 保存 CSV
    csv_path = OUTPUT_DIR / "dcim_top10_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["OrderID", "Camera", "Model", "TotalFrames", "TotalDets",
                         "DPF", "AvgConf", "AvgMaskIoU", "PeakFrame", "PeakDets", "PeakConf"])
        for r in all_results:
            writer.writerow([
                r.order_id, r.camera, r.model, r.total_frames, r.total_dets,
                r.avg_dets_per_frame, r.avg_confidence, r.avg_mask_iou,
                r.peak_frame_idx, r.peak_frame_dets, r.peak_frame_conf,
            ])
    print(f"\n[CSV] Results: {csv_path}")

    # 保存 JSON
    json_path = OUTPUT_DIR / "dcim_top10_results.json"
    with open(json_path, "w") as f:
        json.dump([r.__dict__ for r in all_results], f, indent=2, ensure_ascii=False)
    print(f"[JSON] Results: {json_path}")

    # 打印汇总
    print("\n" + "=" * 70)
    print("Summary by Order")
    print("=" * 70)

    for order_id, _ in TOP10_ORDERS:
        print(f"\n{order_id}:")
        for cam in ["top", "bot"]:
            for model_name in MODELS:
                r = next((x for x in all_results if x.order_id == order_id and x.camera == cam and x.model == model_name), None)
                if r:
                    print(f"  [{cam:>3}] {model_name:<8} DPF={r.avg_dets_per_frame:.2f} Conf={r.avg_confidence:.3f} Mask={r.avg_mask_iou:.3f} Peak={r.peak_frame_dets}dets@{r.peak_frame_idx}")

    print("\n[Done] Peak frames saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
