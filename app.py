import streamlit as st
import re
import os
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO
import tensorflow as tf
from tensorflow import keras

# ==================================================================================
# KONFIGURASI
# ==================================================================================
st.set_page_config(page_title="Sistem Deteksi Plat Nomor", page_icon="🚗", layout="wide")

# Path ke model-model yang sudah dilatih
DETECTION_MODEL_PATH = 'runs/train/license_plate_detector6/weights/best.pt'
DATE_DETECTION_MODEL_PATH = 'runs/train/date_detector2/weights/best.pt'
OCR_MODEL_PATH = 'ocr_model_terbaik.keras'

# Parameter gambar untuk OCR
IMG_HEIGHT = 50
IMG_WIDTH = 200

# Buat folder untuk unggahan sementara jika belum ada
os.makedirs("uploads", exist_ok=True)

# ==================================================================================
# MEMUAT SEMUA MODEL
# ==================================================================================
def ctc_loss_fn(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    loss = keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

@st.cache_resource
def load_yolo_model(model_path):
    try: return YOLO(model_path)
    except Exception as e: st.error(f"Gagal memuat model YOLO di {model_path}: {e}"); return None

@st.cache_resource
def load_ocr_model(model_path):
    try: return keras.models.load_model(model_path, custom_objects={'ctc_loss_fn': ctc_loss_fn})
    except Exception as e: st.error(f"Gagal memuat model OCR Keras: {e}"); return None

characters = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
plate_detector_model = load_yolo_model(DETECTION_MODEL_PATH)
date_detector_model = load_yolo_model(DATE_DETECTION_MODEL_PATH)
ocr_model = load_ocr_model(OCR_MODEL_PATH)

# ==================================================================================
# FUNGSI-FUNGSI PEMBANTU
# ==================================================================================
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
    img_model_input = cv2.resize(img_proc, (IMG_WIDTH, IMG_HEIGHT)) # Resize paksa
    img_model_input = img_model_input.astype(np.float32) / 255.0
    img_model_input = np.transpose(img_model_input, (1, 0))
    img_model_input = np.expand_dims(img_model_input, axis=[0, -1])
    prediction = ocr_model_instance.predict(img_model_input, verbose=0)
    return decode_predictions(prediction)

# --- FUNGSI 'cek_status_dari_tanggal' DIHAPUS UNTUK SEMENTARA ---
# (Kita tidak membutuhkannya jika kita tidak membaca tanggal)

# --- FUNGSI 'process_image' DIMODIFIKASI ---
def process_image_path(image_path):
    """
    Fungsi untuk memproses gambar statis dari path.
    Mengembalikan: (teks_plat, gambar_plat, gambar_tanggal)
    """
    detections = []
    
    if not all([plate_detector_model, ocr_model, date_detector_model]): 
        return []
    
    frame = cv2.imread(image_path)
    if frame is None:
        return []

    results_plate = plate_detector_model(frame, verbose=False)[0]
    
    for res_plate in results_plate.boxes.data.tolist():
        x1_p, y1_p, x2_p, y2_p, score_p, _ = res_plate
        if score_p > 0.5:
            cropped_plate = frame[int(y1_p):int(y2_p), int(x1_p):int(x2_p)]
            
            plate_text_raw = run_ocr(cropped_plate, ocr_model)
            validated_plate_text = re.sub(r'[^A-Z0-9]', '', plate_text_raw).upper()
            
            if not validated_plate_text: continue 
            
            results_date = date_detector_model(cropped_plate, verbose=False)[0]
            
            # Variabel untuk menyimpan gambar crop tanggal
            cropped_date_image = None 

            for res_date in results_date.boxes.data.tolist():
                x1_d, y1_d, x2_d, y2_d, score_d, _ = res_date
                if score_d > 0.2: 
                    # KITA HANYA MENG-CROP GAMBARNYA
                    cropped_date_image = cropped_plate[int(y1_d):int(y2_d), int(x1_d):int(x2_d)]
                    
                    # --- SEMUA LOGIKA OCR & STATUS TANGGAL DIHAPUS ---
                    break # Hentikan setelah menemukan tanggal pertama
            
            detections.append({
                "text": validated_plate_text,
                "image": cropped_plate,
                "date_image": cropped_date_image # Kembalikan gambar crop tanggal
            })
            
    return detections

# ==================================================================================
# ANTARMUKA APLIKASI WEB (DIMODIFIKASI UNTUK MENAMPILKAN CROP TANGGAL)
# ==================================================================================
st.title("🚗 Sistem Deteksi Plat Nomor Otomatis")
st.write("Unggah gambar kendaraan untuk mendeteksi plat nomor dan melihat hasil deteksi tanggal.")

uploaded_file = st.file_uploader("Pilih sebuah gambar...", type=["jpg", "jpeg", "png"], key="image_uploader")

if uploaded_file is not None:
    temp_path = os.path.join("uploads", uploaded_file.name)
    with open(temp_path, "wb") as f: 
        f.write(uploaded_file.getbuffer())
    
    col1, col2 = st.columns(2)
    with col1:
        st.image(temp_path, caption='Gambar Asli', use_column_width=True)
    
    if st.button('Proses Gambar', use_container_width=True, type="primary"):
        with st.spinner('Menganalisis gambar...'):
            all_results = process_image_path(temp_path) # Panggil fungsi yang benar

        with col2:
            if all_results:
                st.info(f"Berhasil mendeteksi **{len(all_results)}** plat nomor!")
                
                for i, result in enumerate(all_results):
                    st.markdown(f"--- \n ### 🚗 Hasil Deteksi #{i+1}")
                    
                    st.success(f"**Nomor Plat Terdeteksi: {result['text']}**")
                    st.image(result['image'], caption=f'Area Plat Nomor #{i+1}', channels="BGR")
                    
                    # --- TAMPILKAN HASIL DETEKSI TANGGAL ---
                    if result['date_image'] is not None:
                        st.info("Hasil Deteksi Area Tanggal:")
                        st.image(result['date_image'], caption=f'Area Tanggal #{i+1}', channels="BGR")
                    else:
                        st.warning("Tanggal Tidak Terdeteksi.")
            else:
                st.error("Tidak ada plat nomor valid yang terdeteksi pada gambar.")
    
    if os.path.exists(temp_path):
        os.remove(temp_path)