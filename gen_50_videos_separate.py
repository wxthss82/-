"""
生成 5×2×5 = 50 个可视化视频（top/bot 分开处理）。

特点：
- 选取 5 个订单，总帧数在 400~1600 之间
- _0（顶部）和 _1（底部）分别输出，不拼接
- 严格跳帧：每 4 帧只保留 1 帧（索引 0,4,8...），即 1/4
- 每个 camera 单独排名，文件名标注 🥇🥈🥉

输出：output_50_videos/
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor


# ------------------------------------------------------------------------------
# 配置：5 个订单（总帧数 400~1600）
# ------------------------------------------------------------------------------
ORDERS = [
    ("V1", "SW0031426050614530413686"),   # 1486 帧
    ("V2", "SW0031426050616362271445"),   # 962 帧
    ("V3", "SW0031426050704043111827"),   # 918 帧
    ("V4", "SW0031426050704151128762"),   # 653 帧
    ("V5", "SW0031426050709070224115"),   # 589 帧
]

MODELS = ["modelA", "modelB", "modelCC", "modelDD", "modelEE"]

COLORS = {
    "modelA": (0, 255, 0),
    "modelB": (255, 0, 0),
    "modelCC": (0, 0, 255),
    "modelDD": (0, 255, 255),
    "modelEE": (255, 0, 255),
}

SKIP_EVERY_N = 4        # 每 4 帧保留 1 帧（保留索引能被 4 整除的帧：0,4,8...）
CONF_THRESHOLD = 0.25
OUTPUT_DIR = Path("output_50_videos")
OUTPUT_DIR.mkdir(exist_ok=True)


def get_video_path(order_id, cam):
    base = Path("Test_Videos") / order_id
    return base / f"{order_id}_{cam}.mp4"


def evaluate(segmentor, model_name, vlabel, order_id, cam):
    """评估模型在单条视频上的表现"""
    path = get_video_path(order_id, cam)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    confidences, mask_ious, inference_ms, det_counts = [], [], [], []
    frames_processed = 0

    for frame_idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % SKIP_EVERY_N != 0:
            continue

        t0 = time.perf_counter()
        objs = segmentor.infer(frame, model=model_name)
        t1 = time.perf_counter()

        inference_ms.append((t1 - t0) * 1000)
        det_counts.append(len(objs))
        frames_processed += 1
        for obj in objs:
            confidences.append(obj.confidence)
            mask_ious.append(obj.mask_iou)

    cap.release()

    avg_dpf = sum(det_counts) / max(frames_processed, 1)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    avg_mask = float(np.mean(mask_ious)) if mask_ious else 0.0
    avg_ms = float(np.mean(inference_ms)) if inference_ms else 0.0
    fps = 1000.0 / max(avg_ms, 0.001)

    return {
        "model": model_name, "video": vlabel, "cam": cam,
        "frames_processed": frames_processed,
        "total_dets": sum(det_counts),
        "avg_dets_per_frame": round(avg_dpf, 3),
        "avg_confidence": round(avg_conf, 4),
        "avg_mask_iou": round(avg_mask, 4),
        "fps": round(fps, 1),
    }


def compute_scores(results):
    all_dpf = [r["avg_dets_per_frame"] for r in results]
    all_conf = [r["avg_confidence"] for r in results]
    all_mask = [r["avg_mask_iou"] for r in results]
    all_fps = [r["fps"] for r in results]
    all_det_frames = [r["total_dets"] / max(r["frames_processed"], 1) for r in results]

    def norm(val, vals):
        min_v, max_v = (min(vals), max(vals)) if vals else (0, 1)
        if max_v - min_v < 1e-6:
            return 50.0
        return 100.0 * (val - min_v) / (max_v - min_v)

    for r in results:
        sr = norm(r["avg_dets_per_frame"], all_dpf) * 0.30
        sq = norm(r["avg_confidence"], all_conf) * 0.15 + norm(r["avg_mask_iou"], all_mask) * 0.15
        sp = norm(r["fps"], all_fps) * 0.20
        st = norm(r["total_dets"] / max(r["frames_processed"], 1), all_det_frames) * 0.20
        r["score_total"] = round(sr + sq + sp + st, 2)
    return results


def get_rankings(results):
    medals = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣"}
    rankings = {}
    for vlabel, cam in [(v, c) for v, _ in ORDERS for c in ("0", "1")]:
        key = (vlabel, cam)
        model_scores = [(m, next(r["score_total"] for r in results
                                  if r["model"] == m and r["video"] == vlabel and r["cam"] == cam))
                        for m in MODELS]
        model_scores.sort(key=lambda x: x[1], reverse=True)
        rankings[key] = []
        for rank, (m, s) in enumerate(model_scores, 1):
            rankings[key].append((m, s, rank, medals[rank]))
    return rankings


def draw_detections(vis, objs, color):
    for obj in objs:
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
            contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(vis, contours, -1, color, 2)
        label = f"{obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def process_video(vlabel, order_id, cam, segmentor, rankings, scores):
    path = get_video_path(order_id, cam)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"[Skip] Cannot open {path}")
        return

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cam_name = "top" if cam == "0" else "bot"
    rank_list = rankings[(vlabel, cam)]

    writers = {}
    rank_info = {}
    for m, s, rank, medal in rank_list:
        rank_info[m] = (rank, medal)
        out_name = f"vis_{vlabel}_{cam_name}_{m}_rank{rank}{medal}.mp4"
        out_path = OUTPUT_DIR / out_name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writers[m] = cv2.VideoWriter(str(out_path), fourcc, in_fps, (in_w, in_h))
        print(f"    [Writer] {out_name}")

    frame_idx = 0
    written_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % SKIP_EVERY_N != 0:
            frame_idx += 1
            continue

        all_objs = {}
        for m in MODELS:
            try:
                all_objs[m] = segmentor.infer(frame, model=m)
            except Exception as e:
                print(f"[Error] {m} on {vlabel}-{cam_name} frame {frame_idx}: {e}")
                all_objs[m] = []

        for m in MODELS:
            color = COLORS.get(m, (0, 255, 0))
            score = scores[(m, vlabel, cam)]
            vis = frame.copy()
            vis = draw_detections(vis, all_objs[m], color)

            panel = [
                f"Video: {vlabel}  Cam: {cam_name.upper()}",
                f"Model: {m}  Rank: #{rank_info[m][0]} {rank_info[m][1]}",
                f"Frame: {written_idx} (src:{frame_idx}/{total})",
                f"Dets: {len(all_objs[m])}  Score: {score:.1f}",
            ]
            overlay = vis.copy()
            ph = len(panel) * 22 + 14
            pw = 320
            cv2.rectangle(overlay, (8, 8), (8 + pw, 8 + ph), (0, 0, 0), -1)
            vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0)
            for pi, line in enumerate(panel):
                cv2.putText(vis, line, (18, 28 + pi * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            writers[m].write(vis)

        frame_idx += 1
        written_idx += 1
        if written_idx % 100 == 0:
            print(f"    {vlabel}-{cam_name}: {written_idx} written")

    cap.release()
    for w in writers.values():
        w.release()
    print(f"  [Done] {vlabel}-{cam_name}: {written_idx} frames -> 5 videos")


def main():
    print("=" * 70)
    print("Generating 5×2×5 = 50 Separate-Camera Visualization Videos")
    print("=" * 70)
    print(f"Keep 1 out of every {SKIP_EVERY_N} frames (keep ~{100/SKIP_EVERY_N:.0f}%)")
    print()

    print("[Loading models...]")
    segmentor = MultiModelSegmentor(device=None, conf_threshold=CONF_THRESHOLD)
    for m in MODELS:
        segmentor.load(m)

    # 1. 评估
    print("\n[Evaluating models...]")
    all_results = []
    for vlabel, order_id in ORDERS:
        for cam in ("0", "1"):
            cam_name = "top" if cam == "0" else "bot"
            print(f"\n  Order: {order_id} ({vlabel}) {cam_name}")
            for model_name in MODELS:
                print(f"    -> {model_name} ...", end=" ", flush=True)
                result = evaluate(segmentor, model_name, vlabel, order_id, cam)
                if result:
                    all_results.append(result)
                    print(f"DPF={result['avg_dets_per_frame']:.2f} "
                          f"Conf={result['avg_confidence']:.3f} "
                          f"Mask={result['avg_mask_iou']:.3f} "
                          f"FPS={result['fps']:.1f}")
                else:
                    print("SKIP")

    # 2. 排名
    all_results = compute_scores(all_results)
    rankings = get_rankings(all_results)
    scores = {(r["model"], r["video"], r["cam"]): r["score_total"] for r in all_results}

    print("\n[Rankings per Video-Camera]")
    for vlabel, _ in ORDERS:
        for cam in ("0", "1"):
            cam_name = "top" if cam == "0" else "bot"
            print(f"  {vlabel}-{cam_name}: ", end="")
            for m, s, rank, medal in rankings[(vlabel, cam)]:
                print(f"{medal}{m}({s:.1f}) ", end="")
            print()

    # 3. 渲染
    print("\n[Rendering videos...]")
    for vlabel, order_id in ORDERS:
        print(f"\n>>> Processing {vlabel}: {order_id}")
        for cam in ("0", "1"):
            process_video(vlabel, order_id, cam, segmentor, rankings, scores)

    # 4. 汇总
    print("\n" + "=" * 70)
    print("All 50 videos saved to:", OUTPUT_DIR)
    print("=" * 70)
    files = sorted(OUTPUT_DIR.glob("vis_*.mp4"))
    print(f"Total files: {len(files)}")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:<50} {size_mb:>7.1f} MB")


if __name__ == "__main__":
    main()
