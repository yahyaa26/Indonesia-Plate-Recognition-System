from ultralytics import YOLO

model = YOLO('yolov8n.pt')

if __name__ == '__main__':
    results = model.train(
        data='datasets/deteksi-tanggal-plat.v1i.yolov8/data.yaml',
        epochs=100,
        imgsz=64, 
        project='runs/train',
        name='date_detector' 
    )