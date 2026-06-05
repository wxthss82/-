"""
分批生成 DCIM 可视化视频（modelA，跳帧处理以加速）。
用法：python gen_dcim_videos_batch.py --start 0 --end 10 --skip 4
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor


DCIM_BASE = Path("DCIM/J2_DET_20260602200047_20260602200048/DCIM")
OUTPUT_DIR = Path("output_dcim_top10_videos")
OUTPUT_DIR.mkdir(exist_ok=True)

ORDERS = [
    "SW0031426050718140037016",
    "SW0031426050702212750423",
    "SW0031426050614530413686",
    "SW0031426050722515882041",
    "SW0031426050623321301403",
    "SW0031426050723180514834",
    "SW0031426050716272287725",
    "SW0031426050800183483477",
    "SW0031426050805345645166",
    "SW0031426050717081403816",
]

COLOR = (0, 255, 0)


def process_video(video_path, order_id, camera, segmentor, skip=4):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [Skip] Cannot open: {video_path}")
        return None

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_w, out_h = 640, 360
    out_fps = in_fps / skip
    out_path = OUTPUT_DIR / f"{order_id}_{camera}_modelA.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (out_w, out_h))

    total_dets = 0
    confidences = []
    processed = 0
    t_start = time.perf_counter()

    for i in range(0, total, skip):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            break

        objs = segmentor.infer(frame, model="modelA")
        total_dets += len(objs)
        processed += 1

        vis = cv2.resize(frame, (out_w, out_h))
        scale_x = out_w / in_w
        scale_y = out_h / in_h

        for obj in objs:
            confidences.append(obj.confidence)
            x1 = int(obj.bbox[0] * scale_x)
            y1 = int(obj.bbox[1] * scale_y)
            x2 = int(obj.bbox[2] * scale_x)
            y2 = int(obj.bbox[3] * scale_y)
            cv2.rectangle(vis, (x1, y1), (x2, y2), COLOR, 2)
            label = f"{obj.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw, y1), COLOR, -1)
            cv2.putText(vis, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        panel = [f"Order: {order_id}", f"Cam: {camera}", f"Frame: {i}/{total}", f"Dets: {len(objs)}"]
        overlay = vis.copy()
        cv2.rectangle(overlay, (8, 8), (220, 8 + len(panel) * 20 + 8), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)
        for pi, line in enumerate(panel):
            cv2.putText(vis, line, (16, 26 + pi * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(vis)

        if processed % 50 == 0:
            print(f"    {order_id} {camera}: {i}/{total} (processed {processed})", flush=True)

    cap.release()
    writer.release()

    elapsed = time.perf_counter() - t_start
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    dpf = total_dets / max(processed, 1)
    print(f"  -> {order_id} {camera}: {total}f processed={processed} dets={total_dets} DPF={dpf:.2f} Conf={avg_conf:.3f} Time={elapsed:.1f}s")
    return {"order": order_id, "camera": camera, "frames": total, "processed": processed, "dets": total_dets, "dpf": dpf, "avg_conf": avg_conf}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--skip", type=int, default=4, help="Process every Nth frame")
    args = parser.parse_args()

    segmentor = MultiModelSegmentor(device=None, conf_threshold=0.25)
    segmentor.load("modelA")

    for idx in range(args.start, min(args.end, len(ORDERS))):
        order_id = ORDERS[idx]
        order_dir = DCIM_BASE / order_id
        video_top = order_dir / f"{order_id}_0.mp4"
        video_bot = order_dir / f"{order_id}_1.mp4"

        print(f"\n[{idx+1}] {order_id}")
        for cam, vpath in [("top", video_top), ("bot", video_bot)]:
            if vpath.exists():
                process_video(vpath, order_id, cam, segmentor, args.skip)
            else:
                print(f"  [Skip] {cam}: not found")

    print("\n[Done] Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
