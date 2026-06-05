"""
队列评估器：逐个评估 50 个任务，更新 task_queue.json 分数。

用法：
    .venv/bin/python queue_eval.py          # 评估所有 pending 任务
    .venv/bin/python queue_eval.py --resume  # 跳过已评估的
"""
import sys
import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from model_manager import MultiModelSegmentor

QUEUE_FILE = Path("task_queue.json")
SKIP_EVERY_N = 4
CONF_THRESHOLD = 0.25


def load_queue():
    with open(QUEUE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_queue(queue):
    with open(QUEUE_FILE, "w", encoding="utf-8") as f:
        json.dump(queue, f, indent=2, ensure_ascii=False)


def evaluate_task(task, segmentor):
    video_path = task["video_path"]
    model = task["model"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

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
        objs = segmentor.infer(frame, model=model)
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
        "score_dpf": round(avg_dpf, 3),
        "score_conf": round(avg_conf, 4),
        "score_mask": round(avg_mask, 4),
        "score_fps": round(fps, 1),
        "frames_processed": frames_processed,
    }


def compute_scores(queue):
    evaluated = [t for t in queue if t.get("score_dpf") is not None]
    if not evaluated:
        return

    all_dpf = [r["score_dpf"] for r in evaluated]
    all_conf = [r["score_conf"] for r in evaluated]
    all_mask = [r["score_mask"] for r in evaluated]
    all_fps = [r["score_fps"] for r in evaluated]

    def norm(val, vals):
        min_v, max_v = (min(vals), max(vals)) if vals else (0, 1)
        if max_v - min_v < 1e-6:
            return 50.0
        return 100.0 * (val - min_v) / (max_v - min_v)

    for r in evaluated:
        sr = norm(r["score_dpf"], all_dpf) * 0.30
        sq = norm(r["score_conf"], all_conf) * 0.15 + norm(r["score_mask"], all_mask) * 0.15
        sp = norm(r["score_fps"], all_fps) * 0.20
        st = norm(r["score_dpf"], all_dpf) * 0.20
        r["score_total"] = round(sr + sq + sp + st, 2)

    for t in evaluated:
        for q in queue:
            if q["task_id"] == t["task_id"]:
                q["score_total"] = t["score_total"]
                q["score_dpf"] = t["score_dpf"]
                q["score_conf"] = t["score_conf"]
                q["score_mask"] = t["score_mask"]
                q["score_fps"] = t["score_fps"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    queue = load_queue()
    total = len(queue)

    if args.resume:
        tasks = [t for t in queue if t.get("score_dpf") is None]
    else:
        tasks = [t for t in queue if t["status"] == "pending"]

    print(f"[Eval] Total: {total} | To evaluate: {len(tasks)}")

    segmentor = MultiModelSegmentor(device=args.device, conf_threshold=CONF_THRESHOLD)

    for task in tasks:
        model = task["model"]
        segmentor.load(model)

        print(f"\n[Task {task['task_id']}/50] {task['vlabel']}-{task['cam_name']} | {model}")
        print(f"  Video: {task['video_path']}")

        task["status"] = "running"
        save_queue(queue)

        try:
            metrics = evaluate_task(task, segmentor)
            task.update(metrics)
            task["status"] = "evaluated"
            print(f"  -> DPF={metrics['score_dpf']} Conf={metrics['score_conf']} "
                  f"Mask={metrics['score_mask']} FPS={metrics['score_fps']}")
        except Exception as e:
            task["status"] = "failed"
            print(f"  -> FAILED: {e}")

        save_queue(queue)
        segmentor.unload(model)

    # 统一计算 score_total
    compute_scores(queue)
    save_queue(queue)

    done = sum(1 for t in queue if t["status"] == "evaluated")
    print(f"\n[Done] Evaluated: {done}/{total}")
    print(f"[Queue] Saved: {QUEUE_FILE}")


if __name__ == "__main__":
    main()
