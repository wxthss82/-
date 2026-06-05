"""
模型-视频 交叉评估矩阵：在多个视频上评估多个模型，生成分数表格。

用法：
    uv run python eval_matrix.py

输出：
    - output_eval_matrix/ 目录：可视化视频 + 评估报告
    - eval_matrix.csv：交叉表（模型 × 视频）
    - eval_ranking.csv：模型综合排名
    - eval_report.json：完整原始数据
"""

import sys
import json
import csv
import time
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor, ModelRegistry


# ------------------------------------------------------------------------------
# 配置
# ------------------------------------------------------------------------------
VIDEOS = [
    ("V1", "Test_Videos/SW0031426050600032727617/SW0031426050600032727617_0.mp4"),
    ("V2", "Test_Videos/SW0031426050603453550638/SW0031426050603453550638_0.mp4"),
    ("V3", "Test_Videos/SW0031426050610090502581/SW0031426050610090502581_0.mp4"),
    ("V4", "Test_Videos/SW0031426050614530413686/SW0031426050614530413686_0.mp4"),
    ("V5", "Test_Videos/SW0031426050616362271445/SW0031426050616362271445_0.mp4"),
]

MODELS = ["modelA", "modelB", "modelCC", "modelDD", "modelEE"]

MAX_FRAMES = 9999  # 评估所有完整帧
CONF_THRESHOLD = 0.25
DEVICE = None      # auto

OUTPUT_DIR = Path("output_eval_matrix")
OUTPUT_DIR.mkdir(exist_ok=True)


@dataclass
class EvalResult:
    """单个 (model, video) 的评估结果"""
    model: str
    video: str
    video_path: str
    frames_processed: int
    total_dets: int
    avg_dets_per_frame: float
    avg_confidence: float
    avg_mask_iou: float
    avg_inference_ms: float
    fps: float

    # 综合分数 (0-100)
    score_recall: float = 0.0      # 召回分
    score_quality: float = 0.0     # 质量分
    score_speed: float = 0.0       # 速度分
    score_total: float = 0.0       # 总分


def evaluate_model_on_video(segmentor, model_name, video_label, video_path, max_frames=120):
    """评估单个模型在单个视频上的表现"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Eval] SKIP {video_label}: cannot open {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(max_frames, total_frames)

    confidences = []
    mask_ious = []
    inference_ms = []
    det_counts = []
    frames_with_dets = 0

    for frame_idx in range(limit):
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        objs = segmentor.infer(frame, model=model_name)
        t1 = time.perf_counter()

        ms = (t1 - t0) * 1000
        inference_ms.append(ms)
        det_counts.append(len(objs))

        if len(objs) > 0:
            frames_with_dets += 1
            for obj in objs:
                confidences.append(obj.confidence)
                mask_ious.append(obj.mask_iou)

    cap.release()

    fp = limit
    avg_dpf = sum(det_counts) / max(fp, 1)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    avg_mask = float(np.mean(mask_ious)) if mask_ious else 0.0
    avg_ms = float(np.mean(inference_ms)) if inference_ms else 0.0
    est_fps = 1000.0 / max(avg_ms, 0.001)

    return EvalResult(
        model=model_name,
        video=video_label,
        video_path=video_path,
        frames_processed=fp,
        total_dets=sum(det_counts),
        avg_dets_per_frame=round(avg_dpf, 3),
        avg_confidence=round(avg_conf, 4),
        avg_mask_iou=round(avg_mask, 4),
        avg_inference_ms=round(avg_ms, 2),
        fps=round(est_fps, 1),
    )


def compute_scores(results):
    """
    计算综合分数。

    评分维度：
    - Recall (30%): detections per frame，越高越好
    - Quality (30%): confidence + mask_iou 综合
    - Speed (20%): FPS，越高越好
    - Stability (20%): 有检测的帧占比，越高越好
    """
    # 先找出各维度全局最大最小值，用于归一化
    all_dpf = [r.avg_dets_per_frame for r in results]
    all_conf = [r.avg_confidence for r in results]
    all_mask = [r.avg_mask_iou for r in results]
    all_fps = [r.fps for r in results]
    all_det_frames = [r.total_dets / max(r.frames_processed, 1) for r in results]

    def norm(val, vals, invert=False):
        """归一化到 0-100"""
        min_v = min(vals) if vals else 0
        max_v = max(vals) if vals else 1
        if max_v - min_v < 1e-6:
            return 50.0
        if invert:
            return 100.0 * (1.0 - (val - min_v) / (max_v - min_v))
        return 100.0 * (val - min_v) / (max_v - min_v)

    for r in results:
        r.score_recall = norm(r.avg_dets_per_frame, all_dpf) * 0.30
        r.score_quality = (
            norm(r.avg_confidence, all_conf) * 0.15 +
            norm(r.avg_mask_iou, all_mask) * 0.15
        )
        r.score_speed = norm(r.fps, all_fps) * 0.20
        r.score_stability = norm(r.total_dets / max(r.frames_processed, 1), all_det_frames) * 0.20
        r.score_total = round(
            r.score_recall + r.score_quality + r.score_speed + r.score_stability, 2
        )

    return results


def generate_vis_video(segmentor, model_name, video_label, video_path, max_frames=120):
    """生成单个可视化视频（用最佳模型）"""
    cap = cv2.VideoCapture(video_path)
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(max_frames, total)

    out_path = OUTPUT_DIR / f"vis_{video_label}_{model_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, in_fps, (in_w, in_h))

    colors = {"modelA": (0, 255, 0), "modelB": (255, 0, 0), "modelCC": (0, 0, 255),
              "modelDD": (0, 255, 255), "modelEE": (255, 0, 255)}

    for i in range(limit):
        ret, frame = cap.read()
        if not ret:
            break

        objs = segmentor.infer(frame, model=model_name)
        vis = frame.copy()

        for obj in objs:
            x1, y1, x2, y2 = obj.bbox
            color = colors.get(model_name, (0, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
                contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, color, 2)

            label = f"{obj.confidence:.2f} mi:{obj.mask_iou:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
            cv2.putText(vis, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 信息面板
        panel = [
            f"Video: {video_label}",
            f"Model: {model_name}",
            f"Frame: {i}/{limit}",
            f"Dets: {len(objs)}",
        ]
        overlay = vis.copy()
        cv2.rectangle(overlay, (10, 10), (250, 10 + len(panel)*22 + 10), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.6, vis, 0.4, 0)
        for pi, line in enumerate(panel):
            cv2.putText(vis, line, (20, 32 + pi*22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(vis)

    cap.release()
    writer.release()
    print(f"[Vis] Saved: {out_path}")
    return out_path


def save_csv_matrix(results):
    """保存交叉表 CSV"""
    # 模型 × 视频 的 总分 矩阵
    models = sorted({r.model for r in results})
    videos = sorted({r.video for r in results})

    # 总分矩阵
    csv_path = OUTPUT_DIR / "eval_matrix_score.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Model"] + videos
        writer.writerow(header)
        for m in models:
            row = [m]
            for v in videos:
                score = next((r.score_total for r in results if r.model == m and r.video == v), 0)
                row.append(score)
            writer.writerow(row)
    print(f"[CSV] Score matrix saved: {csv_path}")

    # Det/Frame 矩阵
    csv_path2 = OUTPUT_DIR / "eval_matrix_dpf.csv"
    with open(csv_path2, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for m in models:
            row = [m]
            for v in videos:
                dpf = next((r.avg_dets_per_frame for r in results if r.model == m and r.video == v), 0)
                row.append(round(dpf, 3))
            writer.writerow(row)
    print(f"[CSV] DPF matrix saved: {csv_path2}")

    # Mask IoU 矩阵
    csv_path3 = OUTPUT_DIR / "eval_matrix_mask.csv"
    with open(csv_path3, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for m in models:
            row = [m]
            for v in videos:
                mi = next((r.avg_mask_iou for r in results if r.model == m and r.video == v), 0)
                row.append(round(mi, 4))
            writer.writerow(row)
    print(f"[CSV] MaskIoU matrix saved: {csv_path3}")

    # 速度矩阵
    csv_path4 = OUTPUT_DIR / "eval_matrix_fps.csv"
    with open(csv_path4, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for m in models:
            row = [m]
            for v in videos:
                fps = next((r.fps for r in results if r.model == m and r.video == v), 0)
                row.append(fps)
            writer.writerow(row)
    print(f"[CSV] FPS matrix saved: {csv_path4}")


def save_ranking(results):
    """按模型聚合排名"""
    model_scores = defaultdict(list)
    model_dpfs = defaultdict(list)
    model_masks = defaultdict(list)
    model_fpss = defaultdict(list)

    for r in results:
        model_scores[r.model].append(r.score_total)
        model_dpfs[r.model].append(r.avg_dets_per_frame)
        model_masks[r.model].append(r.avg_mask_iou)
        model_fpss[r.model].append(r.fps)

    ranking = []
    for m in MODELS:
        ranking.append({
            "Model": m,
            "AvgScore": round(float(np.mean(model_scores[m])), 2),
            "AvgDPF": round(float(np.mean(model_dpfs[m])), 3),
            "AvgMaskIoU": round(float(np.mean(model_masks[m])), 4),
            "AvgFPS": round(float(np.mean(model_fpss[m])), 1),
            "Description": ModelRegistry.get(m).description,
        })

    ranking.sort(key=lambda x: x["AvgScore"], reverse=True)

    csv_path = OUTPUT_DIR / "eval_ranking.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "AvgScore", "AvgDPF", "AvgMaskIoU", "AvgFPS", "Description"])
        writer.writeheader()
        writer.writerows(ranking)
    print(f"[CSV] Ranking saved: {csv_path}")

    return ranking


def print_matrix_table(results):
    """打印漂亮的交叉表到控制台"""
    models = MODELS
    videos = [v[0] for v in VIDEOS]

    print("\n" + "=" * 90)
    print("                     模型 × 视频 综合评分矩阵 (0-100)")
    print("=" * 90)
    print(f"{'Model':<10} " + " ".join([f"{v:>10}" for v in videos]) + f" {'AVG':>10}")
    print("-" * 90)

    for m in models:
        scores = []
        row = f"{m:<10}"
        for v in videos:
            score = next((r.score_total for r in results if r.model == m and r.video == v), 0)
            scores.append(score)
            row += f" {score:>10.1f}"
        avg = np.mean(scores)
        row += f" {avg:>10.1f}"
        print(row)
    print("=" * 90)


def print_ranking_table(ranking):
    print("\n" + "=" * 100)
    print("                              模型综合排名")
    print("=" * 100)
    print(f"{'Rank':<6} {'Model':<10} {'Score':>8} {'DPF':>8} {'MaskIoU':>10} {'FPS':>8} {'Description'}")
    print("-" * 100)
    for i, r in enumerate(ranking, 1):
        print(f"{i:<6} {r['Model']:<10} {r['AvgScore']:>8.1f} {r['AvgDPF']:>8.3f} {r['AvgMaskIoU']:>10.4f} {r['AvgFPS']:>8.1f} {r['Description']}")
    print("=" * 100)


def main():
    print("=" * 70)
    print("Smart Cabinet Model Evaluation Matrix")
    print("=" * 70)

    segmentor = MultiModelSegmentor(device=DEVICE, conf_threshold=CONF_THRESHOLD)
    for m in MODELS:
        segmentor.load(m)

    all_results = []

    # 1. 评估：每个模型 × 每个视频
    for video_label, video_path in VIDEOS:
        print(f"\n[Eval] Video: {video_label} -> {video_path}")
        for model_name in MODELS:
            print(f"  -> Evaluating {model_name} ...", end=" ", flush=True)
            result = evaluate_model_on_video(segmentor, model_name, video_label, video_path, MAX_FRAMES)
            if result:
                all_results.append(result)
                print(f"DPF={result.avg_dets_per_frame:.2f} Conf={result.avg_confidence:.3f} Mask={result.avg_mask_iou:.3f} FPS={result.fps:.1f}")

    # 2. 计算综合分数
    all_results = compute_scores(all_results)

    # 3. 保存 JSON 报告
    report_path = OUTPUT_DIR / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2, ensure_ascii=False)
    print(f"\n[Report] JSON saved: {report_path}")

    # 4. 保存 CSV 矩阵
    save_csv_matrix(all_results)

    # 5. 保存排名
    ranking = save_ranking(all_results)

    # 6. 打印表格
    print_matrix_table(all_results)
    print_ranking_table(ranking)

    # 7. 生成 5 个可视化视频（每个视频用评分最高的模型）
    print("\n[Vis] Generating visualization videos...")
    for video_label, video_path in VIDEOS:
        # 找出该视频上表现最好的模型
        best_model = max(
            [r for r in all_results if r.video == video_label],
            key=lambda r: r.score_total
        ).model
        print(f"  {video_label}: best model = {best_model}")
        generate_vis_video(segmentor, best_model, video_label, video_path, MAX_FRAMES)

    print("\n[Done] All outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
