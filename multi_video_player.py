#!/usr/bin/env python3
"""
多视频同步播放器 —— 用于并排对比观察多个模型检测结果。

用法：
    # 播放指定组（自动扫描 output_50_videos 目录）
    uv run python multi_video_player.py --group V1_bot

    # 播放指定组，启动即全屏
    uv run python multi_video_player.py --group V1_top --fullscreen

    # 直接指定5个视频文件
    uv run python multi_video_player.py --videos a.mp4 b.mp4 c.mp4 d.mp4 e.mp4

    # 自动扫描所有组，按 Tab 循环切换
    uv run python multi_video_player.py

快捷键：
    Space          播放 / 暂停
    → / D          下一帧
    ← / A          上一帧
    ↑ / W          加快播放速度 (+0.25x)
    ↓ / S          减慢播放速度 (-0.25x)
    R              重置速度 1.0x
    Home           跳到第一帧
    End            跳到最后一帧
    F              全屏切换
    Tab            切换到下一组视频
    1~5            单独播放/暂停对应视频
    Esc / Q        退出（全屏时 Esc 先退出全屏）
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# 视频面板
# ---------------------------------------------------------------------------


class VideoPanel(QWidget):
    """单个视频面板：标题 + 视频画面"""

    def __init__(self, video_path: str, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.cap = cv2.VideoCapture(str(video_path))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.current_frame = 0
        self.model_name = self._extract_model_name(video_path)
        self._paused = False

        # ---- UI ----
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        self.title_label = QLabel(self._title_text())
        self.title_label.setStyleSheet(
            "color: #00e5ff; font-weight: bold; font-size: 13px; padding: 4px;"
        )
        self.title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.title_label)

        self.video_label = QLabel()
        self.video_label.setStyleSheet("background-color: #000;")
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label, 1)

        self.setStyleSheet("background-color: #111;")

    def _extract_model_name(self, path: str) -> str:
        stem = Path(path).stem
        parts = stem.split("_")
        for p in parts:
            if p.startswith("model"):
                return p
        return stem

    def _title_text(self) -> str:
        return f"{self.model_name}  |  {self.current_frame} / {self.total_frames}"

    def read_frame(self, frame_idx: int) -> bool:
        if frame_idx >= self.total_frames:
            frame_idx = max(0, self.total_frames - 1)
        if frame_idx < 0:
            frame_idx = 0

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        self.current_frame = frame_idx

        if ret:
            self._show_frame(frame)

        self.title_label.setText(self._title_text())
        return ret

    def _show_frame(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        label_w = max(self.video_label.width(), 320)
        label_h = max(self.video_label.height(), 180)

        # 保持宽高比缩放
        h, w = frame.shape[:2]
        scale = min(label_w / w, label_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        if new_w != w or new_h != h:
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        bytes_per_line = 3 * new_w
        q_img = QImage(frame.data, new_w, new_h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(q_img))

    def release(self):
        self.cap.release()

    def toggle_pause(self):
        self._paused = not self._paused
        return self._paused


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------


class MultiVideoPlayer(QMainWindow):
    def __init__(
        self,
        video_paths: list[str],
        group_name: str = "",
        all_groups: dict[str, list[str]] | None = None,
    ):
        super().__init__()
        self.video_paths = video_paths
        self.group_name = group_name
        self.all_groups = all_groups or {}
        self.group_keys = sorted(self.all_groups.keys())
        self.current_group_idx = (
            self.group_keys.index(group_name) if group_name in self.group_keys else 0
        )

        self.panels: list[VideoPanel] = []
        self.is_playing = False
        self.playback_speed = 1.0
        self.current_frame = 0
        self.max_frames = 0
        self.base_fps = 25.0
        self._slider_dragging = False

        self._init_ui()
        self._init_videos()
        self._init_timer()
        self._update_title()

        self.read_frame(0)

    # ---- UI 初始化 ----

    def _init_ui(self):
        self.setStyleSheet("background-color: #0a0a0a;")
        self.setMinimumSize(1200, 600)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 视频区域
        self.video_container = QWidget()
        video_layout = QHBoxLayout(self.video_container)
        video_layout.setContentsMargins(4, 4, 4, 4)
        video_layout.setSpacing(6)
        main_layout.addWidget(self.video_container, 1)

        # 控制栏
        controls = QWidget()
        controls.setFixedHeight(64)
        controls.setStyleSheet(
            """
            QWidget { background-color: #1e1e1e; color: #eee; }
            QPushButton {
                background-color: #333; border: 1px solid #555;
                padding: 6px 14px; border-radius: 4px; font-size: 13px;
            }
            QPushButton:hover { background-color: #444; }
            QSlider::groove:horizontal { height: 6px; background: #444; border-radius: 3px; }
            QSlider::handle:horizontal { background: #00e5ff; width: 14px; margin: -4px 0; border-radius: 7px; }
            QLabel { font-size: 13px; }
            """
        )
        ctrl_layout = QHBoxLayout(controls)
        ctrl_layout.setContentsMargins(12, 6, 12, 6)

        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.setFixedWidth(90)
        self.btn_play.clicked.connect(self.toggle_play)
        ctrl_layout.addWidget(self.btn_play)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.valueChanged.connect(self._on_slider_moved)
        ctrl_layout.addWidget(self.slider, 1)

        self.lbl_info = QLabel("帧: 0 / 0  |  速度: 1.0x")
        self.lbl_info.setFixedWidth(220)
        ctrl_layout.addWidget(self.lbl_info)

        main_layout.addWidget(controls)

        # 状态栏提示
        self.statusBar().setStyleSheet("color: #888; background-color: #111; font-size: 12px;")
        self.statusBar().showMessage(
            "Space: 播放/暂停  |  ←/→ 逐帧  |  ↑/↓ 变速  |  F 全屏  |  Tab 切组  |  1~5 单控  |  Q 退出"
        )

    def _update_title(self):
        title = f"多视频同步播放器"
        if self.group_name:
            title += f"  —  {self.group_name}"
        title += f"  (×{self.playback_speed:.2f})"
        self.setWindowTitle(title)

    # ---- 视频加载 ----

    def _init_videos(self):
        for vp in self.video_paths:
            panel = VideoPanel(vp)
            self.panels.append(panel)
            self.video_container.layout().addWidget(panel)

        if self.panels:
            self.max_frames = max(p.total_frames for p in self.panels)
            self.base_fps = self.panels[0].fps or 25.0
            self.slider.setRange(0, self.max_frames - 1)

    def _clear_videos(self):
        for panel in self.panels:
            panel.release()
            panel.setParent(None)
        self.panels.clear()

    def _load_group(self, group_key: str):
        if group_key not in self.all_groups:
            return
        self._clear_videos()
        self.video_paths = self.all_groups[group_key]
        self.group_name = group_key
        self.current_frame = 0
        self.is_playing = False
        self.playback_speed = 1.0
        self._init_videos()
        self._update_title()
        self.btn_play.setText("▶ 播放")
        self.update_timer_interval()
        self.read_frame(0)

    # ---- 播放控制 ----

    def _init_timer(self):
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)
        self.update_timer_interval()

    def update_timer_interval(self):
        interval = int(1000.0 / (self.base_fps * self.playback_speed))
        self.timer.setInterval(max(1, interval))

    def _on_timer_tick(self):
        if self.current_frame < self.max_frames - 1:
            self.current_frame += 1
            self.read_frame(self.current_frame)
            if not self._slider_dragging:
                self.slider.blockSignals(True)
                self.slider.setValue(self.current_frame)
                self.slider.blockSignals(False)
        else:
            self.pause()

    def read_frame(self, frame_idx: int):
        for panel in self.panels:
            if not panel._paused:
                panel.read_frame(frame_idx)
        self.lbl_info.setText(
            f"帧: {frame_idx} / {self.max_frames}  |  速度: {self.playback_speed:.2f}x"
        )

    def toggle_play(self):
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def play(self):
        self.is_playing = True
        self.btn_play.setText("⏸ 暂停")
        self.timer.start()

    def pause(self):
        self.is_playing = False
        self.btn_play.setText("▶ 播放")
        self.timer.stop()

    # ---- 进度条 ----

    def _on_slider_pressed(self):
        self._slider_dragging = True
        self.was_playing = self.is_playing
        self.pause()

    def _on_slider_released(self):
        self._slider_dragging = False
        if getattr(self, "was_playing", False):
            self.play()

    def _on_slider_moved(self, value: int):
        if self._slider_dragging:
            self.current_frame = value
            self.read_frame(value)

    # ---- 快捷键 ----

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()

        if key == Qt.Key_Space:
            self.toggle_play()

        elif key in (Qt.Key_Right, Qt.Key_D):
            self.pause()
            if self.current_frame < self.max_frames - 1:
                self.current_frame += 1
                self.read_frame(self.current_frame)
                self.slider.setValue(self.current_frame)

        elif key in (Qt.Key_Left, Qt.Key_A):
            self.pause()
            if self.current_frame > 0:
                self.current_frame -= 1
                self.read_frame(self.current_frame)
                self.slider.setValue(self.current_frame)

        elif key in (Qt.Key_Up, Qt.Key_W):
            self.playback_speed = round(min(self.playback_speed + 0.25, 4.0), 2)
            self.update_timer_interval()
            self._update_title()
            self.lbl_info.setText(
                f"帧: {self.current_frame} / {self.max_frames}  |  速度: {self.playback_speed:.2f}x"
            )

        elif key in (Qt.Key_Down, Qt.Key_S):
            self.playback_speed = round(max(self.playback_speed - 0.25, 0.25), 2)
            self.update_timer_interval()
            self._update_title()
            self.lbl_info.setText(
                f"帧: {self.current_frame} / {self.max_frames}  |  速度: {self.playback_speed:.2f}x"
            )

        elif key == Qt.Key_R:
            self.playback_speed = 1.0
            self.update_timer_interval()
            self._update_title()
            self.lbl_info.setText(
                f"帧: {self.current_frame} / {self.max_frames}  |  速度: 1.0x"
            )

        elif key == Qt.Key_Home:
            self.pause()
            self.current_frame = 0
            self.read_frame(0)
            self.slider.setValue(0)

        elif key == Qt.Key_End:
            self.pause()
            self.current_frame = self.max_frames - 1
            self.read_frame(self.current_frame)
            self.slider.setValue(self.current_frame)

        elif key == Qt.Key_F:
            self.toggle_fullscreen()

        elif key == Qt.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.close()

        elif key == Qt.Key_Q:
            self.close()

        elif key == Qt.Key_Tab:
            self._next_group()

        elif key == Qt.Key_Backtab:
            self._prev_group()

        elif Qt.Key_1 <= key <= Qt.Key_5:
            idx = key - Qt.Key_1
            if idx < len(self.panels):
                paused = self.panels[idx].toggle_pause()
                self.statusBar().showMessage(
                    f"{'暂停' if paused else '播放'}: {self.panels[idx].model_name}", 2000
                )

        else:
            super().keyPressEvent(event)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _next_group(self):
        if not self.group_keys:
            return
        self.current_group_idx = (self.current_group_idx + 1) % len(self.group_keys)
        self._load_group(self.group_keys[self.current_group_idx])
        self.statusBar().showMessage(f"切换到组: {self.group_keys[self.current_group_idx]}", 2000)

    def _prev_group(self):
        if not self.group_keys:
            return
        self.current_group_idx = (self.current_group_idx - 1) % len(self.group_keys)
        self._load_group(self.group_keys[self.current_group_idx])
        self.statusBar().showMessage(f"切换到组: {self.group_keys[self.current_group_idx]}", 2000)

    # ---- 事件 ----

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 窗口大小改变时重绘当前帧
        if self.panels and not self.is_playing:
            self.read_frame(self.current_frame)

    def closeEvent(self, event):
        for panel in self.panels:
            panel.release()
        event.accept()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def scan_video_groups(video_dir: str) -> dict[str, list[str]]:
    """扫描目录，按 vis_{group}_modelX_... 分组"""
    groups: dict[str, list[str]] = {}
    path = Path(video_dir)

    for f in sorted(path.iterdir()):
        if not f.suffix.lower() == ".mp4":
            continue
        parts = f.stem.split("_")
        # 期望格式: vis V1 bot modelA rank1🥇
        if len(parts) >= 4 and parts[0] == "vis":
            group_key = f"{parts[1]}_{parts[2]}"  # e.g. V1_bot
            groups.setdefault(group_key, []).append(str(f))

    # 每组内部按模型名排序
    for key in groups:
        groups[key].sort(key=lambda p: Path(p).stem)

    return groups


def extract_group_name_from_paths(paths: list[str]) -> str:
    """从视频路径推断组名"""
    if not paths:
        return ""
    parts = Path(paths[0]).stem.split("_")
    if len(parts) >= 3 and parts[0] == "vis":
        return f"{parts[1]}_{parts[2]}"
    return ""


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="多视频同步播放器")
    parser.add_argument(
        "--video-dir",
        default="output_50_videos",
        help="视频根目录 (默认: output_50_videos)",
    )
    parser.add_argument(
        "--group",
        default=None,
        help="指定播放组，例如 V1_bot、V2_top",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        default=None,
        help="直接指定 5 个视频文件路径",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="启动时进入全屏模式",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)

    # ---- 确定播放列表 ----
    video_paths: list[str] = []
    group_name: str = ""
    all_groups: dict[str, list[str]] = {}

    if args.videos:
        video_paths = args.videos
        group_name = extract_group_name_from_paths(video_paths)
    else:
        if not os.path.isdir(args.video_dir):
            print(f"错误: 目录不存在 {args.video_dir}")
            sys.exit(1)

        all_groups = scan_video_groups(args.video_dir)
        if not all_groups:
            print(f"错误: 在 {args.video_dir} 中未找到任何视频组")
            sys.exit(1)

        if args.group:
            if args.group not in all_groups:
                print(f"错误: 组 '{args.group}' 不存在。可用组: {', '.join(sorted(all_groups.keys()))}")
                sys.exit(1)
            video_paths = all_groups[args.group]
            group_name = args.group
        else:
            # 默认取第一组
            first_key = sorted(all_groups.keys())[0]
            video_paths = all_groups[first_key]
            group_name = first_key

    if len(video_paths) != 5:
        print(f"警告: 当前组包含 {len(video_paths)} 个视频，建议 5 个并排对比")

    # ---- 启动窗口 ----
    player = MultiVideoPlayer(
        video_paths=video_paths,
        group_name=group_name,
        all_groups=all_groups,
    )

    # 默认窗口尺寸：按 5×1280x720 估算，加边框和控制栏
    player.resize(6400 + 40, 720 + 100)
    player.show()

    if args.fullscreen:
        player.showFullScreen()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
