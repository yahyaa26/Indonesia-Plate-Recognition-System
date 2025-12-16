import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow Version:", tf.__version__)

# ==================================================================================
# KONFIGURASI
# ==================================================================================
DATASET_PATH = 'datasets/Indonesian License Plate Recognition Dataset' 
IMAGES_PATH = os.path.join(DATASET_PATH, 'images')
TRAIN_LABELS_PATH = os.path.join(DATASET_PATH, 'labels/train_labels.txt')
VAL_LABELS_PATH = os.path.join(DATASET_PATH, 'labels/val_labels.txt')

IMG_HEIGHT = 50
IMG_WIDTH = 200
BATCH_SIZE = 64
EPOCHS = 200 # 200 sudah cukup, EarlyStopping akan menanganinya
EARLY_STOPPING_PATIENCE = 15 

# ==================================================================================
# MEMUAT & MEMPROSES DATA
# ==================================================================================
print("Memuat dataset...")

def load_data_from_file(label_file_path, images_base_path):
    image_paths, labels = [], []
    try:
        with open(label_file_path, 'r') as f:
            for line in f:
                try:
                    filename, label = line.strip().split(',')
                    image_paths.append(os.path.join(images_base_path, filename))
                    labels.append(label)
                except ValueError:
                    print(f"Melewati baris format salah: {line.strip()}")
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan di '{label_file_path}'.")
        return None, None
    return image_paths, labels

train_image_paths, train_labels = load_data_from_file(TRAIN_LABELS_PATH, IMAGES_PATH)
val_image_paths, val_labels = load_data_from_file(VAL_LABELS_PATH, IMAGES_PATH)

if train_image_paths is None or val_image_paths is None:
    exit()

all_labels = train_labels + val_labels
characters = sorted(list(set("".join(all_labels))))
print(f"Jumlah data training: {len(train_image_paths)}")
print(f"Jumlah data validasi: {len(val_image_paths)}")
print(f"Jumlah karakter unik: {len(characters)}")
print(f"Karakter: {' '.join(characters)}")

keys = tf.constant(characters, dtype=tf.string)
values = tf.constant(range(len(characters)), dtype=tf.int64)
char_to_num_table = tf.lookup.StaticHashTable(
    tf.lookup.KeyValueTensorInitializer(keys, values),
    default_value=tf.cast(-1, tf.int64) 
)

num_to_char = {i: char for i, char in enumerate(characters)}
print(f"Ukuran vocabulary: {len(characters)}")

# ==================================================================================
# MEMBUAT PIPA DATA (DATA PIPELINE) DENGAN AUGMENTASI RINGAN
# ==================================================================================

def augment_image(image):
    """Menerapkan augmentasi ringan (kecerahan & kontras) ke gambar."""
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image

def preprocess_image(image_path):
    """Fungsi untuk memuat dan memproses gambar."""
    img = tf.io.read_file(image_path)
    img = tf.io.decode_jpeg(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH]) # Resize "penyok"
    img = tf.transpose(img, perm=[1, 0, 2])
    return img

def vectorize_label(label):
    """Fungsi untuk mengubah teks label menjadi angka (vektor) menggunakan HashTable."""
    label_chars = tf.strings.unicode_split(label, input_encoding="UTF-8")
    return char_to_num_table.lookup(label_chars)

def create_dataset(image_paths, labels, should_augment=False):
    """Membuat tf.data.Dataset dan menerapkan augmentasi jika diperlukan."""
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(
        lambda path, label: (preprocess_image(path), vectorize_label(label)),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    if should_augment:
        dataset = dataset.map(
            lambda image, label: (augment_image(image), label),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    dataset = dataset.padded_batch(
        BATCH_SIZE,
        padded_shapes=([IMG_WIDTH, IMG_HEIGHT, 1], [None]),
        padding_values=(0.0, tf.cast(len(characters), tf.int64))
    )
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset(train_image_paths, train_labels, should_augment=True)
val_dataset = create_dataset(val_image_paths, val_labels, should_augment=False)

# ==================================================================================
# MEMBANGUN MODEL CRNN
# ==================================================================================
def build_crnn_model():
    """Membangun arsitektur model CRNN dengan satu input dan satu output."""
    input_img = layers.Input(shape=(IMG_WIDTH, IMG_HEIGHT, 1), name="image", dtype="float32")
    x = layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(input_img)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Reshape(target_shape=(x.shape[1], x.shape[2] * x.shape[3]))(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    output = layers.Dense(len(characters) + 1, activation="softmax", name="output")(x)
    model = keras.models.Model(inputs=input_img, outputs=output, name="crnn_ocr_simple")
    return model

def ctc_loss_fn(y_true, y_pred):
    """Fungsi loss CTC yang berdiri sendiri."""
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    loss = keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

crnn_model = build_crnn_model()
crnn_model.compile(optimizer=keras.optimizers.Adam(), loss=ctc_loss_fn)
crnn_model.summary()

# ==================================================================================
# MELATIH MODEL
# ==================================================================================
print("\nMemulai pelatihan model OCR dengan augmentasi RINGAN...")

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint("ocr_model_terbaik.keras", monitor="val_loss", save_best_only=True, verbose=1)
]

history = crnn_model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==================================================================================
# MENYIMPAN MODEL & HASIL
# ==================================================================================
print("\nPelatihan selesai. Memuat model terbaik untuk disimpan...")

best_model = keras.models.load_model("ocr_model_terbaik.keras", custom_objects={'ctc_loss_fn': ctc_loss_fn})

try:
    prediction_model = keras.models.Model(
        best_model.get_layer(name="image").input, best_model.get_layer(name="output").output
    )
    prediction_model.save("ocr_model_prediksi.keras")
    print("Model final untuk prediksi disimpan sebagai 'ocr_model_prediksi.keras'")
except ValueError as e:
    print(f"Gagal menyimpan model prediksi (ini opsional, model terbaik tetap aman): {e}")

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig('training_loss_plot_augmented.png')
print("Grafik loss disimpan sebagai 'training_loss_plot_augmented.png'")