import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
import numpy as np

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='runs/train/yolo11-BiFPN-test/weights/best.pt')
    parser.add_argument('--name', type=str, default='yolo11-BiFPN-test')
    args = parser.parse_args()

    model = YOLO(args.model)
    metrics = model.val(
        data=r'data.yaml',
        split='val',
        imgsz=640,
        batch=32,
        workers=2,
        device='0',
        project='runs/val',
        name=args.name,
        cache=False,

    )

    mp = float(getattr(metrics.box, "mp", 0.0))
    mr = float(getattr(metrics.box, "mr", 0.0))
    map50 = float(getattr(metrics.box, "map50", 0.0))
    map5095 = float(getattr(metrics.box, "map", 0.0))

    f1_raw = getattr(metrics.box, "f1", None)
    if f1_raw is None:
        f1 = (2 * mp * mr / (mp + mr + 1e-16))
    else:
        f1_arr = np.asarray(f1_raw, dtype=np.float64).reshape(-1)
        f1 = float(f1_arr.mean()) if f1_arr.size else (2 * mp * mr / (mp + mr + 1e-16))

    speed = getattr(metrics, "speed", {}) or {}
    pre_ms = float(speed.get("preprocess", 0.0) or 0.0)
    inf_ms = float(speed.get("inference", 0.0) or 0.0)
    post_ms = float(speed.get("postprocess", 0.0) or 0.0)
    total_ms = pre_ms + inf_ms + post_ms
    fps_inf = (1000.0 / inf_ms) if inf_ms > 0 else 0.0
    fps_total = (1000.0 / total_ms) if total_ms > 0 else 0.0

    try:
        _, _, _, gflops = model.model.info(detailed=False, verbose=True, imgsz=640)
        gflops = float(gflops or 0.0)
    except Exception:
        gflops = 0.0

    print(f"F1={f1:.4f}  P={mp:.4f}  R={mr:.4f}  mAP50={map50:.4f}  mAP50-95={map5095:.4f}")
    print(
        f"Time(ms/img): preprocess={pre_ms:.3f}  inference={inf_ms:.3f}  postprocess={post_ms:.3f}  total={total_ms:.3f}"
    )
    print(f"FPS: inference_only={fps_inf:.2f}  end_to_end={fps_total:.2f}")
    print(f"GFLOPs={gflops:.3f}")
