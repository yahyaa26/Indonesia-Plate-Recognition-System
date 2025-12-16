import cv2
import numpy as np
from ultralytics import YOLO
import time
import re
import collections 

# KONFIGURASI MODEL
PLATE_DETECTOR_PATH = 'runs/train/license_plate_detector6/weights/best.pt'
CHAR_DETECTOR_PATH = 'runs/train/char_detector_v3/weights/best.pt'  

# 'Kamus' untuk menerjemahkan ID kelas (HARUS SAMA PERSIS dengan data_char_detector.yaml)
CHAR_NAMES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

# FUNGSI-FUNGSI PEMBANTU
def load_yolo_model(model_path):
    print(f"Memuat model YOLO dari: {model_path}")
    try:
        model = YOLO(model_path)
        print("Model YOLO berhasil dimuat.")
        return model
    except Exception as e:
        print(f"Gagal memuat model YOLO: {e}"); return None

def validate_plate(text):
    """Memvalidasi format plat, HANYA MENGEMBALIKAN TEKS JIKA VALID."""
    text = text.replace(" ", "").upper()
    pattern = r"^[A-Z]{1,2}[0-9]{1,4}[A-Z]{0,3}$"
    match = re.match(pattern, text)
    if match and (3 <= len(text) <= 9):
        return text
    return None

def sort_and_read_chars(char_detections, crop_height):
    """
    Mengurutkan karakter terdeteksi menjadi string plat nomor dan tanggal.
    """
    if not char_detections:
        return "", ""

    y_threshold = crop_height * 0.6 
    line1_chars = [] # Plat utama
    line2_chars = [] # Tanggal

    for det in char_detections:
        x1, y1, x2, y2, score, class_id = det
        char_y_center = (y1 + y2) / 2
        char = CHAR_NAMES[int(class_id)]
        
        if char_y_center < y_threshold:
            line1_chars.append((x1, char))
        else:
            line2_chars.append((x1, char))
            
    line1_chars.sort()
    line2_chars.sort()
    
    plate_text = "".join([char for _, char in line1_chars])
    date_text = "".join([char for _, char in line2_chars])
    
    return plate_text, date_text

def get_detections_from_frame(frame, plate_detector, char_detector):
    """
    Menjalankan pipeline YOLO-in-YOLO.
    Mengembalikan list berisi hasil deteksi plat yang valid.
    """
    detections = []
    results_plate = plate_detector(frame, verbose=False, max_det=10)[0] 
    
    for res_plate in results_plate.boxes.data.tolist():
        x1_p, y1_p, x2_p, y2_p, score_p, _ = res_plate
        if score_p > 0.5:
            cropped_plate = frame[int(y1_p):int(y2_p), int(x1_p):int(x2_p)]
            if cropped_plate.size == 0: continue

            # --- MODEL 2: Deteksi Karakter ---
            results_char = char_detector(cropped_plate, verbose=False, conf=0.3)[0]
            char_detections = results_char.boxes.data.tolist()

            # --- Logika Sorting ---
            plate_text, date_text = sort_and_read_chars(char_detections, cropped_plate.shape[0])
            validated_plate_text = validate_plate(plate_text)
            
            if validated_plate_text: 
                detections.append({
                    "plate_text": validated_plate_text,
                    "date_text": re.sub(r'[^0-9]', '', date_text), # Bersihkan teks tanggal
                    "box": (int(x1_p), int(y1_p), int(x2_p), int(y2_p))
                })
    return detections

def iou(boxA, boxB):
    """Menghitung Intersection over Union (IoU) antara dua kotak."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    iou_val = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou_val

# CLASS BARU BUAT LACAK SETIAP PLAT
class TrackedPlate:
    def __init__(self, initial_box):
        self.BUFFER_SIZE = 25
        self.DISPLAY_DURATION = 5.0
        self.MIN_VOTES = 10 
        
        self.buffer_plate = collections.deque(maxlen=self.BUFFER_SIZE)
        self.buffer_date = collections.deque(maxlen=self.BUFFER_SIZE)
        self.last_box = initial_box
        self.last_seen_time = time.time()
        
        self.stabilized_plate_text = ""
        self.stabilized_date_text = ""
        self.display_end_time = 0

    def update(self, new_box, new_plate_text, new_date_text):
        """Memperbarui tracker dengan info frame baru."""
        self.last_box = new_box
        self.last_seen_time = time.time()
        if new_plate_text: self.buffer_plate.append(new_plate_text)
        if new_date_text: self.buffer_date.append(new_date_text)

    def get_stabilized_outputs(self):
        """Mendapatkan teks yang sudah stabil berdasarkan voting."""
        current_time = time.time()
        
        if current_time < self.display_end_time:
            return self.stabilized_plate_text, self.stabilized_date_text

        if len(self.buffer_plate) < self.MIN_VOTES:
            self.stabilized_plate_text, self.stabilized_date_text = "", ""
            return "", ""

        try:
            counter_plate = collections.Counter(self.buffer_plate)
            majority_plate_text = counter_plate.most_common(1)[0][0]
            votes_plate = counter_plate.most_common(1)[0][1]
            
            if votes_plate < self.MIN_VOTES: 
                self.stabilized_plate_text, self.stabilized_date_text = "", ""
                return "", ""
        except IndexError:
            self.stabilized_plate_text, self.stabilized_date_text = "", ""
            return "", ""

        try:
            counter_date = collections.Counter(self.buffer_date)
            majority_date_text = counter_date.most_common(1)[0][0]
        except IndexError:
            majority_date_text = ""

        if majority_plate_text != self.stabilized_plate_text:
            self.stabilized_plate_text = majority_plate_text
            self.stabilized_date_text = majority_date_text
            self.display_end_time = current_time + self.DISPLAY_DURATION
            self.buffer_plate.clear()
            self.buffer_date.clear()
            
        return self.stabilized_plate_text, self.stabilized_date_text

# MAIN LOOP DENGAN LOGIKA PELACAKAN (TRACKING)
def main():
    # 1. Muat model
    plate_detector = load_yolo_model(PLATE_DETECTOR_PATH)
    char_detector = load_yolo_model(CHAR_DETECTOR_PATH)
    
    if not all([plate_detector, char_detector]):
        print("Error: Gagal memuat model. Keluar.")
        return

    # 2. Buka kamera
    cap = cv2.VideoCapture(0) # Ganti 0 dengan path video jika ingin tes file
    if not cap.isOpened():
        print("Error: Tidak bisa membuka kamera.")
        return

    print("\nKamera terbuka. Menjalankan deteksi real-time...")
    print("Tekan 'q' di jendela video untuk keluar.")

    tracked_plates = [] 
    IOU_THRESHOLD = 0.3 
    LOST_TRACK_THRESHOLD = 2.0 
    
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        frame_to_draw = frame.copy()
        current_time = time.time()
        
        # 1. DETEKSI
        detections = get_detections_from_frame(frame, plate_detector, char_detector)
        
        # 2. MATCHING
        matched_track_indices = set()
        unmatched_detection_indices = set(range(len(detections)))
        
        for i, track in enumerate(tracked_plates):
            best_iou = 0; best_match_idx = -1
            for j in unmatched_detection_indices:
                det = detections[j]
                current_iou = iou(track.last_box, det["box"])
                if current_iou > IOU_THRESHOLD and current_iou > best_iou:
                    best_iou = current_iou; best_match_idx = j
            if best_match_idx != -1:
                det = detections[best_match_idx]
                track.update(det["box"], det["plate_text"], det["date_text"])
                matched_track_indices.add(i)
                unmatched_detection_indices.remove(best_match_idx)

        # 3. CULL
        active_tracks = []
        for i, track in enumerate(tracked_plates):
            if current_time - track.last_seen_time < LOST_TRACK_THRESHOLD:
                active_tracks.append(track)
        tracked_plates = active_tracks
        
        # 4. CREATE
        for j in unmatched_detection_indices:
            det = detections[j]
            new_track = TrackedPlate(det["box"])
            new_track.update(det["box"], det["plate_text"], det["date_text"])
            tracked_plates.append(new_track)

        # 5. GAMBAR
        for track in tracked_plates:
            box = track.last_box
            plate_text_display, date_text_display = track.get_stabilized_outputs()
            
            cv2.rectangle(frame_to_draw, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            
            if plate_text_display:
                (w, h), _ = cv2.getTextSize(plate_text_display, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                cv2.rectangle(frame_to_draw, (box[0], box[1] - h - 15), (box[0] + w, box[1] - 10), (0, 0, 0), -1)
                cv2.putText(frame_to_draw, plate_text_display, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            if date_text_display:
                (w, h), _ = cv2.getTextSize(date_text_display, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame_to_draw, (box[0], box[3] + 5), (box[0] + w, box[3] + 15 + h), (0, 0, 0), -1)
                cv2.putText(frame_to_draw, date_text_display, (box[0], box[3] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Tampilkan FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        cv2.putText(frame_to_draw, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Tes Real-time | Model Yolo In Yolo", frame_to_draw)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Streaming dihentikan.")

if __name__ == "__main__":
    main()