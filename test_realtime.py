import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
from tensorflow import keras
import re
import time
from datetime import datetime
import collections # <-- Penting untuk buffer

# ==================================================================================
# KONFIGURASI (Salin dari app.py)
# ==================================================================================
DETECTION_MODEL_PATH = 'runs/train/license_plate_detector6/weights/best.pt'
DATE_DETECTION_MODEL_PATH = 'runs/train/date_detector2/weights/best.pt'
OCR_MODEL_PATH = 'ocr_model_terbaik.keras'
IMG_HEIGHT = 50
IMG_WIDTH = 200
characters = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# ==================================================================================
# FUNGSI-FUNGSI (Salin dari app.py)
# ==================================================================================
def ctc_loss_fn(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    loss = keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss


def load_yolo_model(model_path):
    print(f"Memuat model YOLO dari: {model_path}")
    try:
        model = YOLO(model_path)
        print("Model YOLO berhasil dimuat.")
        return model
    except Exception as e:
        print(f"Gagal memuat model YOLO: {e}"); return None

def load_ocr_model(model_path):
    print(f"Memuat model OCR dari: {model_path}")
    try:
        model = keras.models.load_model(model_path, custom_objects={'ctc_loss_fn': ctc_loss_fn})
        print("Model OCR berhasil dimuat.")
        return model
    except Exception as e:
        print(f"Gagal memuat model OCR: {e}"); return None

def decode_predictions(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    results = keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0][:, :12]
    output_text = []
    for res in results:
        num_to_char_tf = tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(tf.constant(list(range(len(characters))), dtype=tf.int64), tf.constant(characters, dtype=tf.string)), default_value=tf.constant("[UNK]", dtype=tf.string))
        res_chars = tf.strings.reduce_join(num_to_char_tf.lookup(tf.cast(res, tf.int64)))
        output_text.append(res_chars.numpy().decode("utf-8").replace("[UNK]", ""))
    return output_text[0]

def run_ocr(image, ocr_model_instance):
    if image is None or image.size == 0: 
        return "" 
    img_proc = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) > 2 else image
    img_model_input = cv2.resize(img_proc, (IMG_WIDTH, IMG_HEIGHT))
    img_model_input = img_model_input.astype(np.float32) / 255.0
    img_model_input = np.transpose(img_model_input, (1, 0))
    img_model_input = np.expand_dims(img_model_input, axis=[0, -1])
    prediction = ocr_model_instance.predict(img_model_input, verbose=0)
    return decode_predictions(prediction)

def validate_plate(text):
    """Memvalidasi format plat, HANYA MENGEMBALIKAN TEKS JIKA VALID."""
    text = text.replace(" ", "").upper()
    pattern = r"^[A-Z]{1,2}[0-9]{1,4}[A-Z]{0,3}$"
    match = re.match(pattern, text)
    if match and (3 <= len(text) <= 9): # Tambahan filter panjang
        return text
    return None

def get_detections_from_frame(frame, plate_detector, ocr_model):
    """
    Hanya menjalankan model deteksi plat & OCR.
    Mengembalikan list berisi hasil deteksi plat yang valid.
    (Deteksi tanggal dihilangkan untuk meningkatkan FPS)
    """
    detections = []
    # max_det=10 berarti model akan berhenti mencari setelah menemukan 10 plat
    results_plate = plate_detector(frame, verbose=False, max_det=10)[0] 
    
    for res_plate in results_plate.boxes.data.tolist():
        x1_p, y1_p, x2_p, y2_p, score_p, _ = res_plate
        if score_p > 0.5:
            cropped_plate = frame[int(y1_p):int(y2_p), int(x1_p):int(x2_p)]
            plate_text_raw = run_ocr(cropped_plate, ocr_model)
            validated_plate_text = validate_plate(plate_text_raw)
            
            # Hanya tambahkan jika teksnya valid
            if validated_plate_text: 
                detections.append({
                    "text": validated_plate_text,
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

# ==================================================================================
# CLASS BARU UNTUK MELACAK SETIAP PLAT
# ==================================================================================
class TrackedPlate:
    def __init__(self, initial_box):
        # Parameter baru sesuai permintaan Anda
        self.BUFFER_SIZE = 25
        self.DISPLAY_DURATION = 5.0 # Dalam detik
        self.MIN_VOTES = 10 # Minimal 10 suara yang sama untuk mengunci
        
        self.buffer = collections.deque(maxlen=self.BUFFER_SIZE)
        self.last_box = initial_box
        self.last_seen_time = time.time()
        self.stabilized_text = ""
        self.display_end_time = 0

    def update(self, new_box, new_text):
        """Memperbarui tracker dengan info frame baru."""
        self.last_box = new_box
        self.last_seen_time = time.time()
        if new_text:
            self.buffer.append(new_text)

    def get_stabilized_text(self):
        """Mendapatkan teks yang sudah stabil berdasarkan voting."""
        current_time = time.time()
        
        # 1. Cek apakah teks masih dalam "masa kunci" 5 detik
        if current_time < self.display_end_time:
            return self.stabilized_text # Kembalikan teks yang terkunci

        # 2. Waktu kunci habis, cari kesimpulan baru
        if len(self.buffer) < self.MIN_VOTES:
            self.stabilized_text = "" # Belum cukup data
            return ""

        # 3. Hitung suara mayoritas
        try:
            counter = collections.Counter(self.buffer)
            majority_text = counter.most_common(1)[0][0]
            votes = counter.most_common(1)[0][1]
            
            # Hanya kunci jika suara mayoritas cukup dominan (misal > 40% buffer)
            if votes < self.MIN_VOTES: 
                self.stabilized_text = ""
                return ""
        except IndexError:
            self.stabilized_text = ""
            return "" # Buffer kosong

        # 4. Jika teks mayoritas baru ditemukan, "kunci" selama 5 detik
        if majority_text != self.stabilized_text:
            self.stabilized_text = majority_text
            self.display_end_time = current_time + self.DISPLAY_DURATION
            self.buffer.clear() # Kosongkan buffer untuk kesimpulan berikutnya
            
        return self.stabilized_text

# ==================================================================================
# MAIN LOOP DENGAN LOGIKA PELACAKAN (TRACKING)
# ==================================================================================
def main():
    # 1. Muat model
    plate_detector = load_yolo_model(DETECTION_MODEL_PATH)
    ocr_model = load_ocr_model(OCR_MODEL_PATH)
    
    if not all([plate_detector, ocr_model]):
        print("Error: Gagal memuat model. Keluar.")
        return

    # 2. Buka kamera
    cap = cv2.VideoCapture(0) # Ganti 0 dengan path video jika ingin tes file
    if not cap.isOpened():
        print("Error: Tidak bisa membuka kamera.")
        return

    print("\nKamera terbuka. Menjalankan deteksi real-time...")
    print("Tekan 'q' di jendela video untuk keluar.")

    # --- Variabel untuk Pelacakan ---
    tracked_plates = [] # List untuk menyimpan objek TrackedPlate
    IOU_THRESHOLD = 0.3 # Seberapa besar overlap untuk dianggap plat yang sama
    LOST_TRACK_THRESHOLD = 2.0 # Detik sebelum plat dianggap hilang
    # ---------------------------------
    
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        frame_to_draw = frame.copy()
        current_time = time.time()
        
        # 1. DETEKSI: Dapatkan semua deteksi plat dari frame ini
        detections = get_detections_from_frame(frame, plate_detector, ocr_model)
        
        # 2. MATCHING: Cocokkan deteksi baru dengan plat yang sudah dilacak
        matched_track_indices = set()
        unmatched_detection_indices = set(range(len(detections)))
        
        for i, track in enumerate(tracked_plates):
            best_iou = 0
            best_match_idx = -1
            
            for j in unmatched_detection_indices:
                det = detections[j]
                current_iou = iou(track.last_box, det["box"])
                
                if current_iou > IOU_THRESHOLD and current_iou > best_iou:
                    best_iou = current_iou
                    best_match_idx = j
            
            if best_match_idx != -1:
                det = detections[best_match_idx]
                track.update(det["box"], det["text"])
                matched_track_indices.add(i)
                unmatched_detection_indices.remove(best_match_idx)

        # 3. CULL: Hapus plat yang sudah lama tidak terlihat
        active_tracks = []
        for i, track in enumerate(tracked_plates):
            if current_time - track.last_seen_time < LOST_TRACK_THRESHOLD:
                active_tracks.append(track)
        tracked_plates = active_tracks
        
        # 4. CREATE: Buat pelacak baru untuk deteksi yang tidak cocok
        for j in unmatched_detection_indices:
            det = detections[j]
            new_track = TrackedPlate(det["box"])
            new_track.update(det["box"], det["text"])
            tracked_plates.append(new_track)

        # 5. GAMBAR: Loop semua plat yang aktif dan gambar
        for track in tracked_plates:
            box = track.last_box
            text_to_display = track.get_stabilized_text()
            
            # Gambar kotak deteksi
            cv2.rectangle(frame_to_draw, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            
            # Gambar teks yang stabil DI ATAS kotak
            if text_to_display:
                # Tentukan ukuran teks
                (text_width, text_height), baseline = cv2.getTextSize(text_to_display, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
                # Buat kotak latar belakang untuk teks
                cv2.rectangle(frame_to_draw, (box[0], box[1] - text_height - 15), (box[0] + text_width, box[1] - 10 + baseline), (0, 0, 0), -1)
                # Tulis teks
                cv2.putText(frame_to_draw, text_to_display, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Hitung & Tampilkan FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-6) # + 1e-6 untuk menghindari nol
        prev_time = curr_time
        cv2.putText(frame_to_draw, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Test Realtime | Model OCR", frame_to_draw)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Streaming dihentikan.")

if __name__ == "__main__":
    main()