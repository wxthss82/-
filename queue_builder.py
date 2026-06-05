"""
构建任务队列：生成 50 个视频的预测+可视化任务清单。

用法：
    .venv/bin/python queue_builder.py

输出：
    task_queue.json  — 任务队列（可增量执行）
"""
import json
from pathlib import Path
from itertools import product

# 配置
ORDERS = [
    ("V1", "SW0031426050614530413686"),
    ("V2", "SW0031426050616362271445"),
    ("V3", "SW0031426050704043111827"),
    ("V4", "SW0031426050704151128762"),
    ("V5", "SW0031426050709070224115"),
]
MODELS = ["modelA", "modelB", "modelCC", "modelDD", "modelEE"]
SKIP_EVERY_N = 4
OUTPUT_DIR = Path("output_50_videos")


def build_queue():
    queue = []
    task_id = 0

    for vlabel, order_id in ORDERS:
        for cam in ("0", "1"):
            cam_name = "top" if cam == "0" else "bot"
            video_path = str(Path("Test_Videos") / order_id / f"{order_id}_{cam}.mp4")

            for model in MODELS:
                task_id += 1
                out_name = f"vis_{vlabel}_{cam_name}_{model}.mp4"
                out_path = str(OUTPUT_DIR / out_name)

                queue.append({
                    "task_id": task_id,
                    "vlabel": vlabel,
                    "order_id": order_id,
                    "cam": cam,
                    "cam_name": cam_name,
                    "model": model,
                    "video_path": video_path,
                    "out_path": out_path,
                    "status": "pending",      # pending / running / done / failed
                    "score_total": None,
                    "score_dpf": None,
                    "score_conf": None,
                    "score_mask": None,
                    "score_fps": None,
                })

    return queue


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    queue = build_queue()

    with open("task_queue.json", "w", encoding="utf-8") as f:
        json.dump(queue, f, indent=2, ensure_ascii=False)

    print(f"[Queue] Built {len(queue)} tasks")
    print(f"  - {len(ORDERS)} videos × 2 cameras × {len(MODELS)} models = {len(queue)}")
    print(f"  - Skip every {SKIP_EVERY_N} frames (keep 1/{SKIP_EVERY_N})")
    print(f"  - Queue file: task_queue.json")


if __name__ == "__main__":
    main()
