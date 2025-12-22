import streamlit as st
import re
import os
import cv2
import numpy as np
import tempfile
import difflib
from ultralytics import YOLO


st.set_page_config(page_title="Sistem Deteksi Plat ", page_icon="🔢", layout="wide")

DETECTION_MODEL_PATH = 'models/plate_model.pt'
CHAR_DETECTION_MODEL_PATH = 'models/char_model.pt' 

CHAR_NAMES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]


OUTPUT_FOLDER = "hasil_crop"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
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


def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def is_good_for_saving(crop_img):
    h, w = crop_img.shape[:2]
    if w < 90 or h < 25: return False # Terlalu kecil
    aspect_ratio = w / h
    if aspect_ratio < 1.5 or aspect_ratio > 5.0: return False # Rasio aneh
    if calculate_sharpness(crop_img) < 60: return False # Blur
    return True

def validate_plate(text):
    text = text.replace(" ", "").upper()
    pattern = r"^[A-Z]{1,2}[0-9]{1,4}[A-Z]{1,3}$"
    if re.match(pattern, text) and (5 <= len(text) <= 9):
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
        if number_start == -1 or i < number_start: 
            if char == '8': char = 'B'; 
            if char == '0': char = 'D'; 
            if char == '1': char = 'I'; 
            if char == '2': char = 'Z'; 
            if char == '5': char = 'S'; 
            if char == '6': char = 'G'
        elif number_start != -1 and (suffix_start == -1 or i < suffix_start):
            if char == 'B': char = '8'; 
            if char == 'D': char = '0'; 
            if char == 'O': char = '0'; 
            if char == 'S': char = '5'; 
            if char == 'Z': char = '2'; 
            if char == 'I': char = '1'; 
            if char == 'G': char = '6'; 
            if char == 'C': char = '6'
        else:
            if char == '8': char = 'B'; 
            if char == '0': char = 'D'; 
            if char == '5': char = 'S'; 
            if char == '1': char = 'I'; 
            if char == '2': char = 'Z'
        corrected_list.append(char)
    return corrected_list

def sort_read_and_score_chars(char_detections, crop_height):
    if not char_detections: return "", 0.0
    y_threshold = crop_height * 0.65
    line1 = []
    total_conf = 0.0
    count_conf = 0
    for det in char_detections:
        x1, y1, x2, y2, score, cid = det
        char = CHAR_NAMES[int(cid)]
        if (y1 + y2)/2 < y_threshold: 
            line1.append((x1, char))
            total_conf += score
            count_conf += 1
    line1.sort()
    plate_chars = [c for _, c in line1]
    final_text = "".join(correct_common_errors(plate_chars))
    avg_score = (total_conf / count_conf) if count_conf > 0 else 0.0
    return final_text, avg_score


def process_frame_yolo(frame):
    frame_out = frame.copy()
    results_plate = plate_detector_model(frame, verbose=False, max_det=20)[0]
    detections_info = [] 

    for box in results_plate.boxes.data.tolist():
        x1, y1, x2, y2, score, _ = box
        if score < 0.01: continue 

        crop = frame[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0: continue

        char_res = char_detector_model(crop, verbose=False, conf=0.15, agnostic_nms=True)[0]
        p_text, avg_conf = sort_read_and_score_chars(char_res.boxes.data.tolist(), crop.shape[0])
        p_text_valid = validate_plate(p_text)
        
        if p_text_valid:
            # Visualisasi
            cv2.rectangle(frame_out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
            label = f"{p_text_valid} ({avg_conf:.2f})"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame_out, (int(x1), int(y1) - 30), (int(x1) + w, int(y1)), (0, 0, 0), -1)
            cv2.putText(frame_out, label, (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            quality_ok = is_good_for_saving(crop)
            detections_info.append({
                "text": p_text_valid,
                "crop_image": crop,
                "confidence": avg_conf,
                "is_good_quality": quality_ok
            })

    return frame_out, detections_info

def process_image_path(image_path):
    detections = []
    if not all([plate_detector_model, char_detector_model]): return detections 
    frame = cv2.imread(image_path)
    if frame is None: return detections
    results_plate = plate_detector_model(frame, verbose=False, max_det=20)[0]
    for res_plate in results_plate.boxes.data.tolist():
        x1_p, y1_p, x2_p, y2_p, score_p, _ = res_plate
        if score_p > 0.01:
            cropped_plate = frame[int(y1_p):int(y2_p), int(x1_p):int(x2_p)]
            if cropped_plate.size == 0: continue
            results_char = char_detector_model(cropped_plate, verbose=False, conf=0.15, agnostic_nms=True)[0]
            plate_text, avg_conf = sort_read_and_score_chars(results_char.boxes.data.tolist(), cropped_plate.shape[0])
            validated_plate_text = validate_plate(plate_text)
            if not validated_plate_text: continue 
            detections.append({"text": validated_plate_text, "image": cropped_plate, "conf": avg_conf})
    return detections


st.title("🚗 Deteksi Plat Otomatis Indonesia")

tab1, tab2 = st.tabs(["🖼️ Upload Gambar", "📹 Upload Video (Auto Numbering)"])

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
            with col2:
                if all_results:
                    st.info(f"Ditemukan {len(all_results)} plat.")
                    for i, result in enumerate(all_results):
                        st.markdown(f"### Plat: {result['text']}")
                        st.image(result['image'], channels="BGR")
                else:
                    st.warning("Tidak ada plat valid terdeteksi.")
        if os.path.exists(temp_path): os.remove(temp_path)


with tab2:
    st.write("Masukan Vidio yaang ingin diuji: ")
    uploaded_video = st.file_uploader("Pilih video...", type=["mp4", "mov", "avi"])
    
    if uploaded_video:
        video_name_clean = os.path.splitext(uploaded_video.name)[0]
        save_folder = os.path.join(OUTPUT_FOLDER, video_name_clean)
        
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        
        if 'video_pos' not in st.session_state: st.session_state.video_pos = 0
        if 'best_candidates' not in st.session_state: st.session_state.best_candidates = {}
        if 'video_done' not in st.session_state: st.session_state.video_done = False
        
        if 'last_video' not in st.session_state or st.session_state.last_video != uploaded_video.name:
            st.session_state.video_pos = 0
            st.session_state.best_candidates = {}
            st.session_state.video_done = False
            st.session_state.last_video = uploaded_video.name
            
            if os.path.exists(save_folder):
                for f in os.listdir(save_folder):
                    os.remove(os.path.join(save_folder, f))
            else:
                os.makedirs(save_folder)

        col_ctrl1, col_ctrl2 = st.columns([1, 4])
        with col_ctrl1: run = st.checkbox("▶️ Mulai Proses")
        with col_ctrl2: 
            if st.button("⏹️ Reset"): 
                st.session_state.video_pos = 0
                st.session_state.best_candidates = {}
                st.session_state.video_done = False
                st.rerun()

        st_frame = st.empty()
        st_info = st.empty()
        
        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if run and not st.session_state.video_done:
            cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.video_pos)
            frame_skip = 5 # Performance Tuning
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.session_state.video_done = True
                    break
                
                st.session_state.video_pos += 1
                if st.session_state.video_pos % frame_skip != 0: continue
                
                #  Proses Frame
                processed_frame, info = process_frame_yolo(frame)
                
                #  Logic Tournament 
                for item in info:
                    if not item['is_good_quality']: continue 

                    new_text = item['text']
                    new_conf = item['confidence']
                    crop_img = item['crop_image']
                    
                    # Fuzzy Matching
                    best_match_key = None
                    highest_ratio = 0.0
                    for existing_key in st.session_state.best_candidates.keys():
                        ratio = difflib.SequenceMatcher(None, new_text, existing_key).ratio()
                        if ratio > highest_ratio:
                            highest_ratio = ratio
                            best_match_key = existing_key
                    
                    if best_match_key and highest_ratio > 0.75:
                        # Jika sudah ada yang mirip, cek skornya
                        existing_data = st.session_state.best_candidates[best_match_key]
                        
                        if new_conf > existing_data['conf']:
                            first_seen = existing_data['first_frame']
                            del st.session_state.best_candidates[best_match_key]
                            
                            st.session_state.best_candidates[new_text] = {
                                'conf': new_conf, 
                                'img': crop_img, 
                                'first_frame': first_seen
                            }
                    else:
                        # Jika Mobil Baru, catat frame saat ini
                        st.session_state.best_candidates[new_text] = {
                            'conf': new_conf, 
                            'img': crop_img, 
                            'first_frame': st.session_state.video_pos 
                        }

                h, w = processed_frame.shape[:2]
                display_w = 640
                display_h = int(h * (display_w / w))
                st_frame.image(cv2.resize(processed_frame, (display_w, display_h)), channels="BGR", use_column_width=True)
                
                st_info.info(f"Frame: {st.session_state.video_pos}/{total_frames} | Mobil Unik: {len(st.session_state.best_candidates)}")

            cap.release()

    
        if st.session_state.video_done:
            st.success("✅ Video Selesai! Mengurutkan dan menyimpan hasil...")
            
            candidates_list = list(st.session_state.best_candidates.items())
            
            candidates_list.sort(key=lambda x: x[1]['first_frame'])

            progress_bar = st.progress(0)
            
            for idx, (plat_text, data) in enumerate(candidates_list):
                img_data = data['img']
                
                filename = f"{idx + 1}.jpg"
                save_path = os.path.join(save_folder, filename)
                
                cv2.imwrite(save_path, img_data)
                progress_bar.progress((idx + 1) / len(candidates_list))
            
            st.balloons()
            st.success(f"🎉 Selesai! {len(candidates_list)} foto tersimpan rapi (1.jpg - {len(candidates_list)}.jpg) di folder: {save_folder}")
            
            st.write("### 📂 Urutan Kemunculan di Video:")
            cols = st.columns(4)
            for idx, (plat_text, data) in enumerate(candidates_list):
                with cols[idx % 4]:
                    # Tampilkan Nomor dan Plat Asli sebagai Caption
                    caption_text = f"#{idx+1}: {plat_text}"
                    st.image(data['img'], caption=caption_text, channels="BGR")

        elif not run:
             st.info("Tekan 'Mulai Proses' untuk menjalankan.")