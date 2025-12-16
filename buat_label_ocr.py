import os
DATASET_PATH = 'datasets/Indonesian License Plate Recognition Dataset'
LABELS_INPUT_DIR = os.path.join(DATASET_PATH, 'labels')


TRAIN_OUTPUT_FILE = os.path.join(DATASET_PATH, 'labels/train_labels.txt')
VAL_OUTPUT_FILE = os.path.join(DATASET_PATH, 'labels/val_labels.txt')


id_to_char_map = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J',
    20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T',
    30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z'
}


# FUNGSI KONVERSI
def create_ocr_labels(input_dir, output_file):
    """
    Membaca semua file .txt di input_dir, mengurutkan karakter berdasarkan posisi x,
    dan menulis hasilnya ke output_file dalam format 'nama_file,TEKSPLAT'.
    """
    print(f"Memproses file dari: {input_dir}")
    label_files = [f for f in os.listdir(input_dir) if f.endswith('.txt')]
    
    output_lines = []

    for filename in label_files:
        file_path = os.path.join(input_dir, filename)
        
        characters_in_plate = []
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    characters_in_plate.append((x_center, class_id))
        
        
        characters_in_plate.sort()
        
        plate_text = "".join([id_to_char_map.get(cid, '') for x, cid in characters_in_plate])
        
        image_filename = filename.replace('.txt', '.jpg')
        
        output_lines.append(f"{os.path.join(os.path.basename(input_dir), image_filename)},{plate_text}")

    with open(output_file, 'w') as f:
        f.write("\n".join(output_lines))
    
    print(f"Berhasil! File label OCR telah dibuat di: {output_file}")
    print(f"Total {len(output_lines)} baris data diproses.")



#  KONVERSI
if __name__ == "__main__":
    # Buat label untuk data training
    train_input_path = os.path.join(LABELS_INPUT_DIR, 'train')
    create_ocr_labels(train_input_path, TRAIN_OUTPUT_FILE)
    
    print("-" * 30)

    # Buat label untuk data validasi
    val_input_path = os.path.join(LABELS_INPUT_DIR, 'val')
    create_ocr_labels(val_input_path, VAL_OUTPUT_FILE)