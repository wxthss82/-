"""
队列工作器：逐个加载模型、逐个处理视频、逐个生成可视化。

用法：
    .venv/bin/python queue_worker.py          # 从队列头部开始处理
    .venv/bin/python queue_worker.py --resume  # 跳过已完成的任务，继续处理
    .venv/bin/python queue_worker.py --task 7  # 只处理第 7 号任务

特点：
- 每个任务独立加载/卸载模型，内存可控
- 实时更新 task_queue.json 状态
- 支持中断后恢复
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

COLORS = {
    "modelA": (0, 255, 0),
    "modelB": (255, 0, 0),
    "modelCC": (0, 0, 255),
    "modelDD": (0, 255, 255),
    "modelEE": (255, 0, 255),
}


def load_queue():
    with open(QUEUE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_queue(queue):
    with open(QUEUE_FILE, "w", encoding="utf-8") as f:
        json.dump(queue, f, indent=2, ensure_ascii=False)


def evaluate_and_render(task, segmentor):
    """执行单个任务：评估 + 生成可视化视频"""
    video_path = task["video_path"]
    out_path = task["out_path"]
    model = task["model"]
    vlabel = task["vlabel"]
    cam_name = task["cam_name"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- 评估阶段 ---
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

    avg_dpf = sum(det_counts) / max(frames_processed, 1)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    avg_mask = float(np.mean(mask_ious)) if mask_ious else 0.0
    avg_ms = float(np.mean(inference_ms)) if inference_ms else 0.0
    fps = 1000.0 / max(avg_ms, 0.001)

    # --- 渲染阶段 ---
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, in_fps, (in_w, in_h))

    written_idx = 0
    for frame_idx in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % SKIP_EVERY_N != 0:
            continue

        objs = segmentor.infer(frame, model=model)
        vis = frame.copy()
        color = COLORS.get(model, (0, 255, 0))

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

        panel = [
            f"Video: {vlabel}  Cam: {cam_name.upper()}",
            f"Model: {model}",
            f"Frame: {written_idx} (src:{frame_idx}/{total})",
            f"Dets: {len(objs)}",
        ]
        overlay = vis.copy()
        ph = len(panel) * 22 + 14
        pw = 300
        cv2.rectangle(overlay, (8, 8), (8 + pw, 8 + ph), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0)
        for pi, line in enumerate(panel):
            cv2.putText(vis, line, (18, 28 + pi * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(vis)
        written_idx += 1

    cap.release()
    writer.release()

    return {
        "score_total": round(avg_dpf * 30 + avg_conf * 15 + avg_mask * 15 + fps * 0.2, 2),
        "score_dpf": round(avg_dpf, 3),
        "score_conf": round(avg_conf, 4),
        "score_mask": round(avg_mask, 4),
        "score_fps": round(fps, 1),
        "frames_processed": frames_processed,
    }


def run_task(task, segmentor):
    print(f"\n[Task {task['task_id']}/50] {task['vlabel']}-{task['cam_name']} | {task['model']}")
    print(f"  Video: {task['video_path']}")
    print(f"  Output: {task['out_path']}")

    task["status"] = "running"
    queue = load_queue()
    queue[task["task_id"] - 1] = task
    save_queue(queue)

    try:
        metrics = evaluate_and_render(task, segmentor)
        task.update(metrics)
        task["status"] = "done"
        print(f"  -> Done! DPF={metrics['score_dpf']} Conf={metrics['score_conf']} "
              f"Mask={metrics['score_mask']} FPS={metrics['score_fps']}")
    except Exception as e:
        task["status"] = "failed"
        print(f"  -> FAILED: {e}")
        import traceback
        traceback.print_exc()

    queue = load_queue()
    queue[task["task_id"] - 1] = task
    save_queue(queue)
    return task["status"] == "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="跳过已完成的任务")
    parser.add_argument("--task", type=int, default=None, help="只执行指定 task_id")
    parser.add_argument("--device", default=None, help="推理设备: mps / cpu")
    args = parser.parse_args()

    if not QUEUE_FILE.exists():
        print(f"[Error] Queue file not found: {QUEUE_FILE}")
        print("Run: .venv/bin/python queue_builder.py")
        return

    queue = load_queue()
    total = len(queue)
    done = sum(1 for t in queue if t["status"] == "done")
    print(f"[Queue] Total: {total} | Done: {done} | Pending: {total - done}")

    if args.task is not None:
        tasks_to_run = [q for q in queue if q["task_id"] == args.task]
    elif args.resume:
        tasks_to_run = [q for q in queue if q["status"] != "done"]
    else:
        tasks_to_run = [q for q in queue if q["status"] == "pending"]

    if not tasks_to_run:
        print("[Queue] No tasks to run.")
        return

    segmentor = MultiModelSegmentor(device=args.device, conf_threshold=CONF_THRESHOLD)

    success_count = 0
    for task in tasks_to_run:
        model = task["model"]
        segmentor.load(model)

        ok = run_task(task, segmentor)
        if ok:
            success_count += 1

        segmentor.unload(model)

    print(f"\n[Done] {success_count}/{len(tasks_to_run)} tasks succeeded.")
    print(f"[Queue] Updated: {QUEUE_FILE}")


if __name__ == "__main__":
    main()
