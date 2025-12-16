import streamlit as st
import re
import os
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO


st.set_page_config(page_title="Sistem Deteksi Plat Nomor (YOLO-in-YOLO)", page_icon="🚗", layout="wide")

# Path ke model-model yang sudah dilatih
DETECTION_MODEL_PATH = 'runs/train/license_plate_detector6/weights/best.pt'
CHAR_DETECTION_MODEL_PATH = 'runs/train/char_detector_v3/weights/best.pt' 

# Kamus Karakter
CHAR_NAMES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]

# Buat folder untuk unggahan sementara
os.makedirs("uploads", exist_ok=True)


@st.cache_resource
def load_yolo_model(model_path):
    try:
        model = YOLO(model_path)
        st.success(f"Model berhasil dimuat: {model_path}")
        return model
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

plate_detector_model = load_yolo_model(DETECTION_MODEL_PATH)
char_detector_model = load_yolo_model(CHAR_DETECTION_MODEL_PATH)


def validate_plate(text):
    text = text.replace(" ", "").upper()
    pattern = r"^[A-Z]{1,2}[0-9]{1,4}[A-Z]{0,3}$"
    if re.match(pattern, text) and (3 <= len(text) <= 9):
        return text
    return None

def correct_common_errors(char_list):
    corrected_list = []
    number_start = -1
    for i, c in enumerate(char_list):
        if c.isdigit(): number_start = i; break
    suffix_start = -1
    if number_start != -1:
        for i in range(number_start, len(char_list)):
            if i+1 < len(char_list) and not char_list[i].isdigit() and not char_list[i+1].isdigit():
                suffix_start = i; break
        if suffix_start == -1: suffix_start = len(char_list)

    for i, char in enumerate(char_list):
        if number_start == -1 or i < number_start: # Awalan
            if char == '8': char = 'B'; 
            if char == '0': char = 'D'
            if char == '1': char = 'I';
            if char == '2': char = 'Z'
            if char == '5': char = 'S'
            if char == '6': char = 'G'
        elif number_start != -1 and (suffix_start == -1 or i < suffix_start): # Angka
            if char == 'B': char = '8'; 
            if char == 'D': char = '0'; 
            if char == 'O': char = '0'; 
            if char == 'S': char = '5'; 
            if char == 'Z': char = '2'
            if char == 'I': char = '1';
            if char == 'G': char = '6'; 
            if char == 'C': char = '6'
        else: # Akhiran
            if char == '8': char = 'B'; 
            if char == '0': char = 'D'
            if char == '5': char = 'S'
            if char == '1': char = 'I';
            if char == '2': char = 'Z'
        corrected_list.append(char)
    return corrected_list

def sort_and_read_chars(char_detections, crop_height):
    if not char_detections: return ""
    y_threshold = crop_height * 0.65
    line1 = []
   
    for det in char_detections:
        x1, y1, x2, y2, _, cid = det
        char = CHAR_NAMES[int(cid)]
        if (y1 + y2)/2 < y_threshold: line1.append((x1, char))
    
    line1.sort()
    plate_chars = [c for _, c in line1]
    return "".join(correct_common_errors(plate_chars))



def process_frame_yolo(frame):
    """
    Memproses satu frame (gambar/video) dan MENGGAMBAR hasilnya langsung di frame tersebut.
    (Hanya Plat Nomor Utama)
    """
    frame_out = frame.copy()
    results_plate = plate_detector_model(frame, verbose=False, max_det=20)[0]
    detections_info = [] 

    for box in results_plate.boxes.data.tolist():
        x1, y1, x2, y2, score, _ = box
        if score < 0.01: continue 

        crop = frame[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0: continue

        # Deteksi Karakter (YOLO #2)
        char_res = char_detector_model(crop, verbose=False, conf=0.15, agnostic_nms=True)[0]
        
        # Hanya ambil plate_text (tanpa date_text)
        p_text = sort_and_read_chars(char_res.boxes.data.tolist(), crop.shape[0])
        p_text_valid = validate_plate(p_text)
        
        if p_text_valid:
            # Gambar kotak dan teks
            cv2.rectangle(frame_out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
            label = f"{p_text_valid}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            
            cv2.rectangle(frame_out, (int(x1), int(y1) - 30), (int(x1) + w, int(y1)), (0, 0, 0), -1)
            cv2.putText(frame_out, label, (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            detections_info.append({"text": p_text_valid})

    return frame_out, detections_info

def process_image_path(image_path):
    """Fungsi untuk memproses gambar statis dari path (Hanya Plat)."""
    detections = []
    
    if not all([plate_detector_model, char_detector_model]): 
        return detections 
    
    frame = cv2.imread(image_path)
    if frame is None:
        return detections

    results_plate = plate_detector_model(frame, verbose=False, max_det=20)[0]
    
    for res_plate in results_plate.boxes.data.tolist():
        x1_p, y1_p, x2_p, y2_p, score_p, _ = res_plate
        if score_p > 0.01:
            cropped_plate = frame[int(y1_p):int(y2_p), int(x1_p):int(x2_p)]
            if cropped_plate.size == 0: continue

            results_char = char_detector_model(cropped_plate, verbose=False, conf=0.15, agnostic_nms=True)[0]
            char_detections = results_char.boxes.data.tolist()

            plate_text = sort_and_read_chars(char_detections, cropped_plate.shape[0])
            
            validated_plate_text = validate_plate(plate_text)
            if not validated_plate_text: continue 
            
            detections.append({
                "text": validated_plate_text,
                "image": cropped_plate
            })
            
    return detections


st.title("🚗 Sistem Deteksi Plat Nomor (YOLO-in-YOLO)")

tab1, tab2 = st.tabs(["🖼️ Upload Gambar", "📹 Upload Video"])

# --- TAB 1: GAMBAR ---
with tab1:
    uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        temp_path = os.path.join("uploads", uploaded_file.name)
        with open(temp_path, "wb") as f: f.write(uploaded_file.getbuffer())
        
        col1, col2 = st.columns(2)
        original_image = cv2.imread(temp_path)
        col1.image(original_image, caption="Gambar Asli", channels="BGR", use_column_width=True)
        
        if st.button("Proses Gambar", type="primary"):
            with st.spinner("Mendeteksi..."):
                all_results = process_image_path(temp_path)
                
            # Tampilkan Hasil (Tanpa Status)
            with col2:
                if all_results:
                    st.info(f"Berhasil mendeteksi **{len(all_results)}** plat nomor!")
                    for i, result in enumerate(all_results):
                        st.markdown(f"--- \n ### 🚗 Hasil Deteksi #{i+1}")
                        st.success(f"**Nomor Plat Terdeteksi: {result['text']}**")
                        st.image(result['image'], caption=f'Area Plat Nomor #{i+1}', channels="BGR")
                else:
                    st.warning("Tidak ada plat nomor yang terdeteksi.")
        
        if os.path.exists(temp_path): os.remove(temp_path)

# --- TAB 2: VIDEO (DENGAN FITUR PAUSE) ---
with tab2:
    uploaded_video = st.file_uploader("Pilih video...", type=["mp4", "mov", "avi"])
    
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        
        if 'video_pos' not in st.session_state: st.session_state.video_pos = 0
        if 'last_processed_frame' not in st.session_state: st.session_state.last_processed_frame = None
        
        if 'last_video' not in st.session_state or st.session_state.last_video != uploaded_video.name:
            st.session_state.video_pos = 0
            st.session_state.last_processed_frame = None
            st.session_state.last_video = uploaded_video.name

        col_ctrl1, col_ctrl2 = st.columns([1, 4])
        with col_ctrl1:
            run = st.checkbox("▶️ Jalan / ⏸️ Pause")
        with col_ctrl2:
            if st.button("⏹️ Reset Video"):
                st.session_state.video_pos = 0
                st.session_state.last_processed_frame = None
                st.rerun()

        st_frame = st.empty()
        st_info = st.empty()
        
        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if run:
            cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.video_pos)
            frame_skip = 3 
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.success("Video selesai diproses!")
                    st.session_state.video_pos = 0
                    break
                
                st.session_state.video_pos += 1
                if st.session_state.video_pos % frame_skip != 0: continue
                
                processed_frame, info = process_frame_yolo(frame)
                st.session_state.last_processed_frame = processed_frame 
                st.session_state.last_info = info
                
                st_frame.image(processed_frame, channels="BGR", use_column_width=True)
                
                # Tampilkan Info teks (Hanya Plat)
                info_text = f"Frame: {st.session_state.video_pos}/{total_frames}\n"
                if info:
                    info_text += "\n".join([f"🚗 {item['text']}" for item in info])
                st_info.text(info_text)

            cap.release()
        else:
            if st.session_state.last_processed_frame is not None:
                st_frame.image(st.session_state.last_processed_frame, 
                               caption=f"⏸️ Video di-Pause pada frame {st.session_state.video_pos}.", 
                               channels="BGR", use_column_width=True)
                
                if 'last_info' in st.session_state and st.session_state.last_info:
                    st.markdown("### Hasil Deteksi pada Frame Ini:")
                    for item in st.session_state.last_info:
                        st.success(f"🚗 **{item['text']}**")
            else:
                st.info("Tekan 'Jalan' untuk memulai video.")