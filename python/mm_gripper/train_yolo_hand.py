# ============================================================
# 訓練 YOLO26 手部 21 點模型（給 gesture_controller.py --backend yolo 用）
#
# Ultralytics 只提供人體 17 點的 yolo26n-pose.pt，沒有訓練好的手部權重，這支腳本：
#   1. 準備 hand-keypoints 資料集設定（第一次訓練會自動下載約 369 MB 到 --data-dir）
#      ⚠️ 內建 hand-keypoints.yaml 的 flip_idx 會在左右翻轉增強時把拇指 MCP/IP、食指和無名指等標籤對調；
#         手的影像左右翻轉後拇指還是拇指，正確的是「不對調」，這裡改寫成恆等的 flip_idx
#   2. 從 yolo26n-pose.pt（COCO 人體）微調成 21 點手部模型
#   3. 把 best.pt 複製到 models/yolo26n-hand.pt（gesture_controller.py 預設讀這個）
#   4. （選用）匯出 TensorRT engine，推論更快
#
# 用法（conda activate mm_game）：
#   python train_yolo_hand.py                          # 預設 100 epochs，RTX 3060 每輪約 5 分鐘（共約 8 小時）
#   python train_yolo_hand.py --epochs 3 --fraction 0.1   # 先用 10% 資料跑 3 輪，確認整個流程沒問題
#   python train_yolo_hand.py --model yolo26s-pose.pt     # 大一號的模型（準一點、慢一點）
#   python train_yolo_hand.py --resume                    # 訓練中斷（關機 / Ctrl+C）後從上次的進度接著跑
#   python train_yolo_hand.py --val-only                  # 只評估 models/yolo26n-hand.pt
#   python train_yolo_hand.py --export engine             # 訓練完順便匯出 TensorRT（.engine）
#   python train_yolo_hand.py --export-only engine        # 不訓練，只把 models/yolo26n-hand.pt 匯出成 TensorRT
#
# 資料集授權：hand-keypoints 是 CC BY-NC-SA 4.0（非商業用途），用它訓練出來的權重也要遵守。
# ============================================================

import argparse
import os
import shutil
import sys

try:
    import yaml
    import ultralytics  # noqa: F401
except ImportError as e:
    sys.exit(f"缺少套件（{e.name}）：這支腳本要在 conda 環境 mm_game 裡執行\n"
             "  conda activate mm_game\n"
             "  python train_yolo_hand.py")

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
OUT_WEIGHTS = os.path.join(MODELS, "yolo26n-hand.pt")


def parse_args():
    ap = argparse.ArgumentParser(description="在 hand-keypoints 資料集上訓練 YOLO26 手部 21 點模型")
    ap.add_argument("--model", default="yolo26n-pose.pt", help="起始權重（自動下載），yolo26n/s/m-pose.pt")
    ap.add_argument("--data-dir", default=os.path.expanduser("~/datasets/hand-keypoints"),
                    help="資料集放哪裡（不要放進 git 專案資料夾）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32, help="RTX 3060 12GB：n 模型 32、s 模型 16")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="只用部分訓練資料（快速測流程用）")
    ap.add_argument("--project", default=os.path.join(HERE, "runs"), help="訓練紀錄輸出資料夾")
    ap.add_argument("--name", default="hand26")
    ap.add_argument("--out", default=OUT_WEIGHTS, help="訓練完把 best.pt 複製到這裡")
    ap.add_argument("--val-only", action="store_true", help="不訓練，只評估 --out 的權重")
    ap.add_argument("--resume", action="store_true",
                    help="從 <project>/<name>/weights/last.pt 接著訓練（epochs 等設定沿用上次）")
    ap.add_argument("--export", choices=("onnx", "engine"), default=None, help="訓練完匯出格式")
    ap.add_argument("--export-only", choices=("onnx", "engine"), default=None, help="不訓練，只匯出 --out 的權重")
    return ap.parse_args()


def write_dataset_yaml(data_dir):
    """以 Ultralytics 內建的 hand-keypoints.yaml 為底，改成絕對路徑 + 恆等 flip_idx"""
    from ultralytics.utils import ROOT
    with open(ROOT / "cfg" / "datasets" / "hand-keypoints.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = data_dir
    nk = int(cfg["kpt_shape"][0])
    cfg["flip_idx"] = list(range(nk))
    out = os.path.join(MODELS, "hand-keypoints-fixed.yaml")
    os.makedirs(MODELS, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out


def main():
    args = parse_args()
    from ultralytics import YOLO
    data_yaml = write_dataset_yaml(args.data_dir)
    print(f"[訓練] 資料集設定 {data_yaml}（資料放在 {args.data_dir}）")

    if args.export_only:
        path = YOLO(args.out).export(format=args.export_only, imgsz=args.imgsz, quantize=16, device=args.device)
        print(f"[匯出] {path}（用法：python gesture_controller.py --backend yolo --yolo-weights {path}）")
        return

    if args.val_only:
        metrics = YOLO(args.out).val(data=data_yaml, imgsz=args.imgsz, device=args.device,
                                     project=args.project, name=f"{args.name}_val", exist_ok=True)
        print(f"[評估] pose mAP50-95 {metrics.pose.map:.3f}  mAP50 {metrics.pose.map50:.3f}")
        return

    if args.resume:
        last = os.path.join(args.project, args.name, "weights", "last.pt")
        if not os.path.isfile(last):
            raise FileNotFoundError(f"找不到 {last}，沒有可以接續的訓練（--project / --name 要跟上次一樣）")
        import torch
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        if ckpt.get("epoch", -1) < 0 or ckpt.get("optimizer") is None:
            # 已經跑完的 last.pt 不能 resume：Ultralytics 不會報錯，而是用預設設定（人體 coco8-pose 資料集）
            # 重新開一個訓練，最後拿到的是錯的模型
            raise SystemExit(f"[訓練] {last} 已經訓練完成，不需要接續。要訓練更多輪請重新訓練"
                             f"（例如 --model {os.path.join(args.project, args.name, 'weights', 'best.pt')} --epochs N）")
        print(f"[訓練] 從 {last} 接著訓練（已完成第 {ckpt['epoch'] + 1} 輪）")
        results = YOLO(last).train(resume=True)
    else:
        # 只給檔名時下載到 models/（不然 Ultralytics 會下載到目前工作目錄，散落在專案裡）
        start = args.model if os.path.dirname(args.model) or os.path.isfile(args.model) else os.path.join(MODELS, args.model)
        results = YOLO(start).train(
            data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
            workers=args.workers, fraction=args.fraction, project=args.project, name=args.name, exist_ok=True,
            fliplr=0.5,          # flip_idx 已修正，可以放心左右翻轉（左手 / 右手都學得到）
            degrees=15.0,        # 手會轉來轉去，加一點旋轉增強
        )
    best = os.path.join(str(results.save_dir), "weights", "best.pt")
    if not os.path.isfile(best):
        raise RuntimeError(f"找不到訓練結果 {best}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    shutil.copy2(best, args.out)
    print(f"[訓練] 完成，權重複製到 {args.out}")

    metrics = YOLO(args.out).val(data=data_yaml, imgsz=args.imgsz, device=args.device,
                                 project=args.project, name=f"{args.name}_val", exist_ok=True)
    print(f"[評估] pose mAP50-95 {metrics.pose.map:.3f}  mAP50 {metrics.pose.map50:.3f}")

    if args.export:
        path = YOLO(args.out).export(format=args.export, imgsz=args.imgsz, quantize=16, device=args.device)
        print(f"[匯出] {path}（--yolo-weights {path}）")
    print("[訓練] 用法：python gesture_controller.py --backend yolo")


if __name__ == "__main__":
    main()
