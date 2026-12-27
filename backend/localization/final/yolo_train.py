from pathlib import Path
from ultralytics import YOLO, settings
if __name__ == '__main__':
    settings.update({'sync': False})      # no usage analytics
    R = Path(__file__).resolve().parents[2] / '.yolo'; last = R / 'runs/yolo11n/weights/last.pt'
    if last.exists():                     # interrupted run: continue from the last finished epoch
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(R / 'yolo11n-seg.pt')).train(data=str(R / 'data/data.yaml'), epochs=100, patience=25, imgsz=640, batch=8, workers=0, cache=False, seed=0,
            device=0, project=str(R / 'runs'), name='yolo11n', exist_ok=True, plots=False, overlap_mask=True, mask_ratio=2, verbose=False)
