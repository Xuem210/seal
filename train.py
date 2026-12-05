import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='ultralytics/cfg/models/11/yolo11-WTConv-EMA-C2PSA-BiFPN-v2.yaml')
    parser.add_argument('--name', type=str, default='yolo11-WTConv-EMA-C2PSA-BiFPN-v2')
    parser.add_argument('--epochs', type=int, default=150)
    args = parser.parse_args()

    model = YOLO(args.cfg)
    model.train(data=r"data.yaml",
                # task='detect',
                cache=False,
                imgsz=640,
                epochs=args.epochs,
                single_cls=False,  # 是否是单类别检测
                batch=16,
                close_mosaic=10,
                workers=2,
                device='0',
                plots=True,
                optimizer='SGD',  # using SGD 优化器 默认为auto建议大家使用固定的.
                # resume=, # 续训的话这里填写True
                amp=True,  # 如果出现训练损失为Nan可以关闭amp
                project='runs/train',
                name=args.name,
                resume=True,
                )
    print(f"训练完成，模型保存在 runs/train/{args.name} 目录下。")

