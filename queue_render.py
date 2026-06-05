"""
队列渲染器：根据评估分数排名，逐个渲染 50 个可视化视频（带奖牌🏅）。

用法：
    .venv/bin/python queue_render.py          # 渲染所有 evaluated 但未渲染的任务
    .venv/bin/python queue_render.py --resume  # 跳过已完成的
"""
import sys
import json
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

MEDALS = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣"}


def load_queue():
    with open(QUEUE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_queue(queue):
    with open(QUEUE_FILE, "w", encoding="utf-8") as f:
        json.dump(queue, f, indent=2, ensure_ascii=False)


def compute_rankings(queue):
    """按 (vlabel, cam) 分组，计算每个模型在该组内的排名"""
    rankings = {}
    groups = {}
    for t in queue:
        if t.get("score_total") is None:
            continue
        key = (t["vlabel"], t["cam"])
        groups.setdefault(key, []).append(t)

    for key, tasks in groups.items():
        tasks_sorted = sorted(tasks, key=lambda x: x["score_total"], reverse=True)
        for rank, t in enumerate(tasks_sorted, 1):
            rankings[(t["vlabel"], t["cam"], t["model"])] = (rank, MEDALS[rank])
    return rankings


def render_task(task, segmentor, rank, medal):
    video_path = task["video_path"]
    out_dir = Path(task["out_path"]).parent
    model = task["model"]
    vlabel = task["vlabel"]
    cam_name = task["cam_name"]

    out_name = f"vis_{vlabel}_{cam_name}_{model}_rank{rank}{medal}.mp4"
    out_path = str(out_dir / out_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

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
            f"Model: {model}  Rank: #{rank} {medal}",
            f"Frame: {written_idx} (src:{frame_idx}/{total})",
            f"Dets: {len(objs)}  Score: {task['score_total']:.1f}",
        ]
        overlay = vis.copy()
        ph = len(panel) * 22 + 14
        pw = 340
        cv2.rectangle(overlay, (8, 8), (8 + pw, 8 + ph), (0, 0, 0), -1)
        vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0)
        for pi, line in enumerate(panel):
            cv2.putText(vis, line, (18, 28 + pi * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(vis)
        written_idx += 1

    cap.release()
    writer.release()
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    queue = load_queue()
    total = len(queue)

    rankings = compute_rankings(queue)

    if args.resume:
        tasks = [t for t in queue if t["status"] == "evaluated"]
    else:
        tasks = [t for t in queue if t["status"] == "evaluated"]

    print(f"[Render] Total queue: {total} | Ready to render: {len(tasks)}")

    segmentor = MultiModelSegmentor(device=args.device, conf_threshold=CONF_THRESHOLD)

    success = 0
    for task in tasks:
        model = task["model"]
        key = (task["vlabel"], task["cam"], task["model"])
        if key not in rankings:
            print(f"[Skip] No ranking for task {task['task_id']}")
            continue

        rank, medal = rankings[key]
        segmentor.load(model)

        print(f"\n[Task {task['task_id']}/50] {task['vlabel']}-{task['cam_name']} | {model} | Rank #{rank} {medal}")

        task["status"] = "rendering"
        save_queue(queue)

        try:
            out_path = render_task(task, segmentor, rank, medal)
            task["status"] = "done"
            task["out_path"] = out_path
            print(f"  -> Saved: {out_path}")
            success += 1
        except Exception as e:
            task["status"] = "failed"
            print(f"  -> FAILED: {e}")
            import traceback
            traceback.print_exc()

        save_queue(queue)
        segmentor.unload(model)

    print(f"\n[Done] Rendered: {success}/{len(tasks)}")
    print(f"[Queue] Saved: {QUEUE_FILE}")


if __name__ == "__main__":
    main()
