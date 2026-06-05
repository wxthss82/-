"""
生成 5×5 = 25 个可视化视频（双摄像头版）。

特点：
- 选取 5 个订单，总帧数在 400~1600 之间
- 同时处理 _0（顶部）和 _1（底部）视频
- 每 4 帧跳过 1 帧（保留 0,1,2, 跳过 3）
- 每个订单横向拼接 top+bottom，5 个模型分别输出
- 按模型表现排名，文件名中标注 🥇🥈🥉

输出：output_25_videos_dual/
"""

import sys
import csv
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor, ModelRegistry


# ------------------------------------------------------------------------------
# 配置：5 个订单（总帧数 400~1600）
# ------------------------------------------------------------------------------
ORDERS = [
    ("V1", "SW0031426050614530413686"),   # 1486 帧 🏅 内容最丰富
    ("V2", "SW0031426050616362271445"),   # 962 帧  🥈 时长适中
    ("V3", "SW0031426050704043111827"),   # 918 帧  🥉 场景多样
    ("V4", "SW0031426050704151128762"),   # 653 帧
    ("V5", "SW0031426050709070224115"),   # 589 帧
]

MODELS = ["modelA", "modelB", "modelCC", "modelDD", "modelEE"]

# 颜色配置 (BGR)
COLORS = {
    "modelA": (0, 255, 0),    # 绿
    "modelB": (255, 0, 0),    # 蓝
    "modelCC": (0, 0, 255),   # 红
    "modelDD": (0, 255, 255), # 黄
    "modelEE": (255, 0, 255), # 紫
}

SKIP_EVERY_N = 4        # 每 4 帧跳过 1 帧（即保留 3/4）
CONF_THRESHOLD = 0.25
OUTPUT_DIR = Path("output_25_videos_dual")
OUTPUT_DIR.mkdir(exist_ok=True)


# ------------------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------------------
def get_video_paths(order_id):
    """返回 (top_path, bot_path)"""
    base = Path("Test_Videos") / order_id
    top = base / f"{order_id}_0.mp4"
    bot = base / f"{order_id}_1.mp4"
    return top, bot


def evaluate_model_on_order(segmentor, model_name, vlabel, order_id):
    """评估模型在单个订单（top+bot）上的表现"""
    top_path, bot_path = get_video_paths(order_id)

    confidences = []
    mask_ious = []
    inference_ms = []
    det_counts = []
    frames_processed = 0

    for path in [top_path, bot_path]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for frame_idx in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            # 跳帧：每 4 帧跳过第 4 帧（索引 3,7,11...）
            if frame_idx % SKIP_EVERY_N == SKIP_EVERY_N - 1:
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
        "model": model_name,
        "video": vlabel,
        "order_id": order_id,
        "frames_processed": frames_processed,
        "total_dets": sum(det_counts),
        "avg_dets_per_frame": round(avg_dpf, 3),
        "avg_confidence": round(avg_conf, 4),
        "avg_mask_iou": round(avg_mask, 4),
        "avg_inference_ms": round(avg_ms, 2),
        "fps": round(fps, 1),
    }


def compute_scores(results):
    """计算综合分数 (0-100)"""
    all_dpf = [r["avg_dets_per_frame"] for r in results]
    all_conf = [r["avg_confidence"] for r in results]
    all_mask = [r["avg_mask_iou"] for r in results]
    all_fps = [r["fps"] for r in results]
    all_det_frames = [r["total_dets"] / max(r["frames_processed"], 1) for r in results]

    def norm(val, vals):
        min_v = min(vals) if vals else 0
        max_v = max(vals) if vals else 1
        if max_v - min_v < 1e-6:
            return 50.0
        return 100.0 * (val - min_v) / (max_v - min_v)

    for r in results:
        score_recall = norm(r["avg_dets_per_frame"], all_dpf) * 0.30
        score_quality = (norm(r["avg_confidence"], all_conf) * 0.15 +
                         norm(r["avg_mask_iou"], all_mask) * 0.15)
        score_speed = norm(r["fps"], all_fps) * 0.20
        score_stability = norm(r["total_dets"] / max(r["frames_processed"], 1), all_det_frames) * 0.20
        r["score_total"] = round(score_recall + score_quality + score_speed + score_stability, 2)

    return results


def get_rankings(results):
    """每个视频内部给模型排名"""
    medals = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣"}
    rankings = {}

    for vlabel, _ in ORDERS:
        model_scores = [(m, next(r["score_total"] for r in results
                                  if r["model"] == m and r["video"] == vlabel))
                        for m in MODELS]
        model_scores.sort(key=lambda x: x[1], reverse=True)
        rankings[vlabel] = []
        for rank, (m, s) in enumerate(model_scores, 1):
            rankings[vlabel].append((m, s, rank, medals[rank]))
    return rankings


def draw_detection(vis, obj, color):
    """在图像上绘制单个检测结果"""
    x1, y1, x2, y2 = obj.bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
        contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            cv2.drawContours(vis, contours, -1, color, 2)

    label = f"{obj.confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
    cv2.putText(vis, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_info_panel(vis, lines, x, y, pw, alpha=0.65):
    """绘制半透明信息面板"""
    ph = len(lines) * 22 + 14
    overlay = vis.copy()
    cv2.rectangle(overlay, (x, y), (x + pw, y + ph), (0, 0, 0), -1)
    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
    for pi, line in enumerate(lines):
        cv2.putText(vis, line, (x + 10, y + 24 + pi * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def process_order(vlabel, order_id, segmentor, rankings, scores):
    """处理单个订单：同时解码 top+bot，5 个模型分别输出"""
    top_path, bot_path = get_video_paths(order_id)

    cap_top = cv2.VideoCapture(str(top_path))
    cap_bot = cv2.VideoCapture(str(bot_path))

    if not cap_top.isOpened() or not cap_bot.isOpened():
        print(f"[Skip] Cannot open videos for {order_id}")
        return

    in_fps = cap_top.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap_top.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap_top.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_top = int(cap_top.get(cv2.CAP_PROP_FRAME_COUNT))
    total_bot = int(cap_bot.get(cv2.CAP_PROP_FRAME_COUNT))

    # 输出尺寸：top 和 bot 横向拼接
    out_w = in_w * 2
    out_h = in_h

    # 创建 5 个 VideoWriter
    writers = {}
    rank_info = {}
    for m, s, rank, medal in rankings[vlabel]:
        rank_info[m] = (rank, medal)
        out_name = f"vis_{vlabel}_{m}_rank{rank}{medal}.mp4"
        out_path = OUTPUT_DIR / out_name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writers[m] = cv2.VideoWriter(str(out_path), fourcc, in_fps, (out_w, out_h))
        print(f"  [Writer] {out_name}")

    frame_idx = 0
    written_idx = 0
    while True:
        ret_top, frame_top = cap_top.read()
        ret_bot, frame_bot = cap_bot.read()
        if not ret_top or not ret_bot:
            break

        # 跳帧：每 4 帧跳过第 4 帧
        if frame_idx % SKIP_EVERY_N == SKIP_EVERY_N - 1:
            frame_idx += 1
            continue

        # 5 个模型分别推理
        all_objs_top = {}
        all_objs_bot = {}
        for m in MODELS:
            try:
                all_objs_top[m] = segmentor.infer(frame_top, model=m)
                all_objs_bot[m] = segmentor.infer(frame_bot, model=m)
            except Exception as e:
                print(f"[Error] {m} on {vlabel} frame {frame_idx}: {e}")
                all_objs_top[m] = []
                all_objs_bot[m] = []

        # 分别渲染并写入
        for m in MODELS:
            color = COLORS.get(m, (0, 255, 0))
            score = scores[(m, vlabel)]

            # 渲染 top
            vis_top = frame_top.copy()
            for obj in all_objs_top[m]:
                draw_detection(vis_top, obj, color)

            # 渲染 bot
            vis_bot = frame_bot.copy()
            for obj in all_objs_bot[m]:
                draw_detection(vis_bot, obj, color)

            # 横向拼接
            vis = np.hstack([vis_top, vis_bot])

            # 信息面板（左上角）
            panel = [
                f"Video: {vlabel}  Order: {order_id}",
                f"Model: {m}  Rank: #{rank_info[m][0]} {rank_info[m][1]}",
                f"Frame: {written_idx} (src:{frame_idx})",
                f"TopDets: {len(all_objs_top[m])}  BotDets: {len(all_objs_bot[m])}",
                f"Score: {score:.1f}",
            ]
            vis = draw_info_panel(vis, panel, 8, 8, 380)

            # 摄像头标签
            cv2.putText(vis, "[TOP]", (in_w // 2 - 40, in_h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(vis, "[BOTTOM]", (in_w + in_w // 2 - 50, in_h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            writers[m].write(vis)

        frame_idx += 1
        written_idx += 1
        if written_idx % 100 == 0:
            print(f"  {vlabel}: {written_idx} frames written (src {frame_idx}/{max(total_top,total_bot)})")

    cap_top.release()
    cap_bot.release()
    for w in writers.values():
        w.release()

    print(f"[Done] {vlabel}: {written_idx} frames -> 5 videos")


# ------------------------------------------------------------------------------
# 主流程
# ------------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Generating 5×5 = 25 Dual-Camera Visualization Videos")
    print("=" * 70)
    print(f"Skip every {SKIP_EVERY_N}th frame (keep ~{100*(SKIP_EVERY_N-1)/SKIP_EVERY_N:.0f}%)")
    print()

    # 加载模型
    print("[Loading models...]")
    segmentor = MultiModelSegmentor(device=None, conf_threshold=CONF_THRESHOLD)
    for m in MODELS:
        segmentor.load(m)

    # 1. 评估：每个模型 × 每个订单（top+bot）
    print("\n[Evaluating models on selected orders...]")
    all_results = []
    for vlabel, order_id in ORDERS:
        print(f"\n  Order: {order_id} ({vlabel})")
        for model_name in MODELS:
            print(f"    -> {model_name} ...", end=" ", flush=True)
            result = evaluate_model_on_order(segmentor, model_name, vlabel, order_id)
            all_results.append(result)
            print(f"DPF={result['avg_dets_per_frame']:.2f} "
                  f"Conf={result['avg_confidence']:.3f} "
                  f"Mask={result['avg_mask_iou']:.3f} "
                  f"FPS={result['fps']:.1f}")

    # 2. 计算分数与排名
    all_results = compute_scores(all_results)
    rankings = get_rankings(all_results)
    scores = {(r["model"], r["video"]): r["score_total"] for r in all_results}

    print("\n[Rankings per Video]")
    for vlabel, rlist in rankings.items():
        print(f"  {vlabel}: ", end="")
        for m, s, rank, medal in rlist:
            print(f"{medal}{m}({s:.1f}) ", end="")
        print()

    # 3. 生成 25 个可视化视频
    print("\n[Rendering videos...]")
    for vlabel, order_id in ORDERS:
        print(f"\n>>> Processing {vlabel}: {order_id}")
        process_order(vlabel, order_id, segmentor, rankings, scores)

    # 4. 完成汇总
    print("\n" + "=" * 70)
    print("All 25 dual-camera videos saved to:", OUTPUT_DIR)
    print("=" * 70)

    files = sorted(OUTPUT_DIR.glob("vis_*.mp4"))
    print(f"\nTotal files: {len(files)}")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:<55} {size_mb:>7.1f} MB")


if __name__ == "__main__":
    main()
