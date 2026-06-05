#!/usr/bin/env python3
"""
多视频同步播放器 (纯 OpenCV 版)

用法：
    # 播放指定组（自动扫描 output_50_videos）
    uv run python multi_video_player_cv.py --group V1_bot

    # 直接指定视频文件
    uv run python multi_video_player_cv.py --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4

    # 自动扫描，从第一组开始，按 Tab 切换
    uv run python multi_video_player_cv.py

快捷键：
    + / = / → / D    下一帧（按当前步长）
    - / _ / ← / A    上一帧（按当前步长）
    ] / } / W / ↑    增加步长
    [ / { / S / ↓    减少步长
    0 / R            重置步长为 1
    Home             跳到第一帧
    End              跳到最后一帧
    PageUp           前进 10 帧
    PageDown         后退 10 帧
    Tab              切换到下一组视频
    1~5              单独暂停/播放对应视频（绿色=播放，红色=暂停）
    F                全屏切换
    P                截图保存
    Q / Esc          退出

鼠标：
    点击底部进度条  →  跳转到对应帧
    点击视频画面    →  切换对应视频播放/暂停
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 颜色与样式常量
# ---------------------------------------------------------------------------
BAR_H = 60          # 底部控制栏高度
MARGIN = 4          # 视频之间间隔
BG_COLOR = (20, 20, 20)
BAR_COLOR = (30, 30, 30)
PROGRESS_BG = (60, 60, 60)
PROGRESS_FG = (0, 200, 255)
TEXT_COLOR = (220, 220, 220)
PAUSE_OVERLAY = (0, 0, 180)   # BGR 红色半透明遮罩
PLAY_OVERLAY = (0, 180, 0)    # BGR 绿色边框
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ---------------------------------------------------------------------------
# 视频组扫描
# ---------------------------------------------------------------------------


def scan_video_groups(video_dir: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    path = Path(video_dir)
    for f in sorted(path.iterdir()):
        if f.suffix.lower() != ".mp4":
            continue
        parts = f.stem.split("_")
        if len(parts) >= 4 and parts[0] == "vis":
            group_key = f"{parts[1]}_{parts[2]}"
            groups.setdefault(group_key, []).append(str(f))
    for key in groups:
        groups[key].sort(key=lambda p: Path(p).stem)
    return groups


def extract_model_name(path: str) -> str:
    for p in Path(path).stem.split("_"):
        if p.startswith("model"):
            return p
    return Path(path).stem


# ---------------------------------------------------------------------------
# 播放器核心
# ---------------------------------------------------------------------------

class VideoSource:
    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.model = extract_model_name(path)
        self.paused = False
        self.current = 0

    def read(self, idx: int):
        idx = max(0, min(idx, self.total - 1))
        if idx != self.current:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self.cap.read()
        self.current = idx
        if not ret or frame is None:
            # 读取失败时返回黑帧
            frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        return frame

    def release(self):
        self.cap.release()


class MultiVideoPlayer:
    def __init__(self, video_paths: list[str], group_name: str = "",
                 all_groups: dict[str, list[str]] | None = None):
        self.sources = [VideoSource(p) for p in video_paths]
        self.group_name = group_name
        self.all_groups = all_groups or {}
        self.group_keys = sorted(self.all_groups.keys())
        self.gidx = self.group_keys.index(group_name) if group_name in self.group_keys else 0

        self.playing = False
        self.speed = 1.0
        self.frame_idx = 0
        self.max_frames = max(s.total for s in self.sources) if self.sources else 0
        self.base_fps = self.sources[0].fps if self.sources else 25.0

        # 统一输出尺寸：取所有视频中宽高比接近 16:9 的最大宽度、最大高度
        self.out_w = max(s.w for s in self.sources) if self.sources else 1280
        self.out_h = max(s.h for s in self.sources) if self.sources else 720
        # 限制单画面不要过大，否则5个拼起来太宽
        self.cell_w = min(self.out_w, 1280)
        self.cell_h = min(self.out_h, 720)
        if self.cell_w != self.out_w or self.cell_h != self.out_h:
            self.cell_h = int(self.cell_w * self.out_h / self.out_w)

        self.win_name = f"MultiVideoPlayer - {group_name}"
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win_name, self.on_mouse)

        # 计算总画布尺寸
        n = len(self.sources)
        self.canvas_w = n * self.cell_w + (n - 1) * MARGIN
        self.canvas_h = self.cell_h + BAR_H
        cv2.resizeWindow(self.win_name, self.canvas_w // 2, self.canvas_h // 2)

    # ---- 加载新组 ----
    def load_group(self, key: str):
        if key not in self.all_groups:
            return
        for s in self.sources:
            s.release()
        self.sources = [VideoSource(p) for p in self.all_groups[key]]
        self.group_name = key
        self.frame_idx = 0
        self.playing = False
        self.speed = 1.0
        self.max_frames = max(s.total for s in self.sources) if self.sources else 0
        self.base_fps = self.sources[0].fps if self.sources else 25.0
        cv2.setWindowTitle(self.win_name, f"MultiVideoPlayer - {key}")

    # ---- 渲染 ----
    def render(self) -> np.ndarray:
        cells = []
        for src in self.sources:
            frame = src.read(self.frame_idx)
            if frame.shape[:2] != (self.cell_h, self.cell_w):
                frame = cv2.resize(frame, (self.cell_w, self.cell_h))
            # 暂停时加红色遮罩
            if src.paused:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (self.cell_w, self.cell_h), PAUSE_OVERLAY, -1)
                frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)
            # 绿色/红色边框
            cv2.rectangle(frame, (0, 0), (self.cell_w - 1, self.cell_h - 1), color, 3)
            # 标题
            title = f"{src.model}  [{src.current}/{src.total}]"
            cv2.putText(frame, title, (10, 30), FONT, 0.7, color, 2)
            cells.append(frame)

        # 横向拼接
        main = cells[0]
        for c in cells[1:]:
            gap = np.zeros((self.cell_h, MARGIN, 3), dtype=np.uint8)
            gap[:] = BG_COLOR
            main = np.hstack([main, gap, c])

        # 底部控制栏
        bar = np.zeros((BAR_H, main.shape[1], 3), dtype=np.uint8)
        bar[:] = BAR_COLOR

        # 进度条背景
        pb_y1, pb_y2 = 18, 38
        cv2.rectangle(bar, (20, pb_y1), (bar.shape[1] - 20, pb_y2), PROGRESS_BG, -1)

        # 进度条前景
        if self.max_frames > 0:
            ratio = self.frame_idx / (self.max_frames - 1)
            px = int(20 + ratio * (bar.shape[1] - 40))
            cv2.rectangle(bar, (20, pb_y1), (px, pb_y2), PROGRESS_FG, -1)
            cv2.circle(bar, (px, (pb_y1 + pb_y2) // 2), 6, (255, 255, 255), -1)

        # 文字信息
        step = getattr(self, '_step', 1)
        info = f"Frame: {self.frame_idx}/{self.max_frames}  |  Step: {step}"
        cv2.putText(bar, info, (20, 55), FONT, 0.6, TEXT_COLOR, 1)

        # 组名放右侧
        if self.group_name:
            tw = cv2.getTextSize(self.group_name, FONT, 0.6, 1)[0][0]
            cv2.putText(bar, self.group_name, (bar.shape[1] - tw - 20, 55), FONT, 0.6, (0, 200, 255), 1)

        return np.vstack([main, bar])

    # ---- 鼠标回调 ----
    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # 点击进度条区域
            if y > self.cell_h + 18 and y < self.cell_h + 38:
                bar_w = self.canvas_w - 40
                ratio = max(0, min(1, (x - 20) / bar_w))
                self.frame_idx = int(ratio * (self.max_frames - 1))
                self.playing = False
                return
            # 点击视频区域 → 切换对应视频暂停
            if y < self.cell_h:
                cell_x = x
                idx = 0
                accumulated = 0
                for i, src in enumerate(self.sources):
                    if accumulated <= cell_x < accumulated + self.cell_w:
                        idx = i
                        break
                    accumulated += self.cell_w + MARGIN
                if idx < len(self.sources):
                    self.sources[idx].paused = not self.sources[idx].paused

    # ---- 主循环 ----
    def run(self):
        self._step = 1
        while True:
            canvas = self.render()
            cv2.imshow(self.win_name, canvas)

            # 阻塞等待按键（按一次走一帧，最精确）
            key = cv2.waitKey(0) & 0xFF

            if key == ord('q') or key == ord('Q') or key == 27:  # Esc
                break

            # 帧前进 / 后退
            elif key in (ord('+'), ord('='), ord('d'), ord('D'), 83):   # + / = / D / →
                self.frame_idx = min(self.frame_idx + self._step, self.max_frames - 1)
            elif key in (ord('-'), ord('_'), ord('a'), ord('A'), 81):   # - / _ / A / ←
                self.frame_idx = max(self.frame_idx - self._step, 0)

            # 步长调整
            elif key in (ord('w'), ord('W'), 82):   # ↑ / W
                self._step = min(self._step + 1, 50)
            elif key in (ord('s'), ord('S'), 84):   # ↓ / S
                self._step = max(self._step - 1, 1)
            elif key in (ord(']'), ord('}')):
                self._step = min(self._step * 2, 50)
            elif key in (ord('['), ord('{')):
                self._step = max(self._step // 2, 1)
            elif key in (ord('0'), ord('r'), ord('R')):
                self._step = 1

            # 快速跳转
            elif key == 8:   # Home
                self.frame_idx = 0
            elif key == 7:   # End
                self.frame_idx = max(0, self.max_frames - 1)
            elif key == 6:   # PageUp
                self.frame_idx = min(self.frame_idx + 10, self.max_frames - 1)
            elif key == 5:   # PageDown
                self.frame_idx = max(self.frame_idx - 10, 0)

            # 组切换
            elif key == 9:   # Tab
                if self.group_keys:
                    self.gidx = (self.gidx + 1) % len(self.group_keys)
                    self.load_group(self.group_keys[self.gidx])

            # 全屏 / 截图
            elif key == ord('f') or key == ord('F'):
                is_full = cv2.getWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN) == 1
                cv2.setWindowProperty(self.win_name, cv2.WND_PROP_FULLSCREEN, 0 if is_full else 1)
            elif key == ord('p') or key == ord('P'):
                snap_path = f"snapshot_{self.group_name}_f{self.frame_idx:04d}.jpg"
                cv2.imwrite(snap_path, canvas)
                print(f"[Snapshot] 已保存: {snap_path}")

            # 单视频控制
            elif ord('1') <= key <= ord('5'):
                idx = key - ord('1')
                if idx < len(self.sources):
                    self.sources[idx].paused = not self.sources[idx].paused

        for s in self.sources:
            s.release()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="多视频同步播放器 (OpenCV)")
    parser.add_argument("--video-dir", default="output_50_videos")
    parser.add_argument("--group", default=None)
    parser.add_argument("--videos", nargs="+", default=None)
    args = parser.parse_args()

    video_paths = []
    group_name = ""
    all_groups = {}

    if args.videos:
        video_paths = args.videos
        group_name = Path(video_paths[0]).stem.split("_")[1] + "_" + Path(video_paths[0]).stem.split("_")[2] if len(Path(video_paths[0]).stem.split("_")) >= 3 else ""
    else:
        if not os.path.isdir(args.video_dir):
            print(f"错误: 目录不存在 {args.video_dir}")
            sys.exit(1)
        all_groups = scan_video_groups(args.video_dir)
        if not all_groups:
            print(f"错误: 未找到视频组")
            sys.exit(1)
        if args.group:
            if args.group not in all_groups:
                print(f"可用组: {', '.join(sorted(all_groups.keys()))}")
                sys.exit(1)
            video_paths = all_groups[args.group]
            group_name = args.group
        else:
            first = sorted(all_groups.keys())[0]
            video_paths = all_groups[first]
            group_name = first

    player = MultiVideoPlayer(video_paths, group_name, all_groups)
    player.run()


if __name__ == "__main__":
    main()
