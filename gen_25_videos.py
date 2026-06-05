"""
生成完整的 5×5=25 个可视化视频矩阵。

优化策略：每个视频只解码一次，5个模型并行推理同一帧，
分别写入 5 个输出视频，节省 80% 的解码 I/O 时间。

输出命名规则：
    vis_{video}_{model}_{rank}_{medal}.mp4
    例如: vis_V1_modelEE_1_🥇.mp4
"""

import sys
import csv
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor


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

# 颜色配置 (BGR)
COLORS = {
    "modelA": (0, 255, 0),    # 绿
    "modelB": (255, 0, 0),    # 蓝
    "modelCC": (0, 0, 255),   # 红
    "modelDD": (0, 255, 255), # 黄
    "modelEE": (255, 0, 255), # 紫
}

OUTPUT_DIR = Path("output_25_videos")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_scores():
    """从之前生成的 CSV 读取每 (model, video) 的分数，用于排名"""
    scores = {}
    csv_path = Path("output_eval_matrix/eval_matrix_score.csv")
    if not csv_path.exists():
        print(f"[Warn] Score CSV not found: {csv_path}, using dummy scores")
        return { (m, v): 50.0 for m in MODELS for v, _ in VIDEOS }

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row["Model"]
            for vlabel, _ in VIDEOS:
                scores[(model, vlabel)] = float(row[vlabel])
    return scores


def get_rankings(scores):
    """每个视频内部给模型排名，返回 {video: [(model, score, rank, medal), ...]}"""
    rankings = {}
    medals = {1: "🥇", 2: "🥈", 3: "🥉", 4: "4️⃣", 5: "5️⃣"}

    for vlabel, _ in VIDEOS:
        model_scores = [(m, scores[(m, vlabel)]) for m in MODELS]
        model_scores.sort(key=lambda x: x[1], reverse=True)
        rankings[vlabel] = []
        for rank, (m, s) in enumerate(model_scores, 1):
            rankings[vlabel].append((m, s, rank, medals[rank]))
    return rankings


def draw_frame(frame, objs, model_name, video_label, frame_idx, total_frames, score):
    """渲染单帧，返回可视化图像"""
    vis = frame.copy()
    color = COLORS.get(model_name, (0, 255, 0))

    # 绘制每个检测
    for obj in objs:
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # mask 轮廓（简化：只在有mask时画）
        if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
            contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                cv2.drawContours(vis, contours, -1, color, 2)

        # 标签
        label = f"{obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 信息面板（左上角半透明）
    panel = [
        f"Video: {video_label}",
        f"Model: {model_name}",
        f"Frame: {frame_idx}/{total_frames}",
        f"Dets: {len(objs)}",
        f"Score: {score:.1f}",
    ]
    overlay = vis.copy()
    ph = len(panel) * 22 + 14
    pw = 260
    cv2.rectangle(overlay, (8, 8), (8 + pw, 8 + ph), (0, 0, 0), -1)
    vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0)
    for pi, line in enumerate(panel):
        cv2.putText(vis, line, (18, 28 + pi * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return vis


def process_video(video_label, video_path, segmentor, rankings, scores):
    """
    处理单个视频：解码一次，5个模型分别推理+渲染，写入5个视频文件。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Skip] Cannot open {video_path}")
        return

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 为该视频创建 5 个 VideoWriter
    writers = {}
    rank_info = {}  # model_name -> (rank, medal)

    for m, s, rank, medal in rankings[video_label]:
        rank_info[m] = (rank, medal)
        out_name = f"vis_{video_label}_{m}_rank{rank}{medal}.mp4"
        out_path = OUTPUT_DIR / out_name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writers[m] = cv2.VideoWriter(str(out_path), fourcc, in_fps, (in_w, in_h))
        print(f"  [Writer] {out_name}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 5 个模型分别推理（已加载到内存，无额外加载开销）
        all_objs = {}
        for m in MODELS:
            try:
                objs = segmentor.infer(frame, model=m)
                all_objs[m] = objs
            except Exception as e:
                print(f"[Error] {m} on {video_label} frame {frame_idx}: {e}")
                all_objs[m] = []

        # 分别渲染并写入
        for m in MODELS:
            score = scores[(m, video_label)]
            vis = draw_frame(frame, all_objs[m], m, video_label, frame_idx, total, score)
            writers[m].write(vis)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  {video_label}: {frame_idx}/{total} frames...")

    cap.release()
    for w in writers.values():
        w.release()

    print(f"[Done] {video_label}: {frame_idx} frames -> 5 videos")


def main():
    print("=" * 70)
    print("Generating 5×5 = 25 Visualization Videos")
    print("=" * 70)

    # 加载分数和排名
    scores = load_scores()
    rankings = get_rankings(scores)

    print("\n[Rankings per Video]")
    for vlabel, rlist in rankings.items():
        print(f"  {vlabel}: ", end="")
        for m, s, rank, medal in rlist:
            print(f"{medal}{m}({s:.1f}) ", end="")
        print()

    # 加载所有模型（只做一次）
    print("\n[Loading models...]")
    segmentor = MultiModelSegmentor(device=None, conf_threshold=0.25)
    for m in MODELS:
        segmentor.load(m)

    # 逐个视频处理（每个视频解码一次，输出5个文件）
    print("\n[Rendering videos...]")
    for vlabel, vpath in VIDEOS:
        print(f"\n>>> Processing {vlabel}: {vpath}")
        process_video(vlabel, vpath, segmentor, rankings, scores)

    print("\n" + "=" * 70)
    print("All 25 videos saved to:", OUTPUT_DIR)
    print("=" * 70)

    # 列出最终文件
    files = sorted(OUTPUT_DIR.glob("vis_*.mp4"))
    print(f"\nTotal files: {len(files)}")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name:<50} {size_mb:>6.1f} MB")


if __name__ == "__main__":
    main()
