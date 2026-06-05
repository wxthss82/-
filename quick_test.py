"""
快速测试：只处理前 N 个订单，验证碎片质量。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from batch_process import process_order
from segmentor import Segmentor
from mask_processor import MaskProcessor
from feature_encoder import FragmentEncoder


def main():
    test_videos_dir = Path("Test_Videos")
    output_base = Path("output_quick_test")
    output_base.mkdir(exist_ok=True)

    # 初始化
    print("[QuickTest] Initializing...")
    segmentor = Segmentor(
        model_path="weights/best_2.pt",
        device="mps",
        conf_threshold=0.20,
        roi=(0, 24, 1280, 672),
    )
    processor = MaskProcessor(target_size=(224, 224))
    encoder = FragmentEncoder(device="mps")

    # 只取前3个
    order_dirs = sorted([d for d in test_videos_dir.iterdir() if d.is_dir()])[:3]
    print(f"[QuickTest] Processing {len(order_dirs)} orders")

    for order_dir in order_dirs:
        print(f"\n[QuickTest] {order_dir.name}")
        result = process_order(order_dir, output_base, segmentor, processor, encoder)
        if result:
            print(f"  top: {result['top']['peaks']} peaks, {result['top']['fragments']} frags")
            print(f"  bot: {result['bot']['peaks']} peaks, {result['bot']['fragments']} frags")

    print(f"\n[QuickTest] Done. Output: {output_base}")


if __name__ == "__main__":
    main()
