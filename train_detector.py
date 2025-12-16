from ultralytics import YOLO

model = YOLO('yolov8n.pt')

if __name__ == '__main__':
    results = model.train(
        data='data.yaml',
        epochs=50, 
        imgsz=640,
        project='runs/train',
        name='license_plate_detector'
    )