from ultralytics import YOLO

model = YOLO('yolov8n.pt') 

if _name_ == '_main_':
    results = model.train(
        data='data_char_detector.yaml', 
        epochs=300,
        imgsz=128,   
        project='runs/train',
        name='char_detector_v3', 
        patience=50,

        degrees=10,
        translate=0.1,
        shear=10,
        perspective=0.001,

        hsv_h=0.015,  # variasi warna
        hsv_s=0.7,    # variasi saturasi
        hsv_v=0.4,    # variasi kecerahan
    )