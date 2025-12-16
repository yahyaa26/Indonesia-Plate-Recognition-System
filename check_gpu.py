import torch

print("Mengecek ketersediaan CUDA...")

if torch.cuda.is_available():
    print(f" GPU berhasil terdeteksi!")
    print(f"Nama GPU: {torch.cuda.get_device_name(0)}")
    print(f"Versi CUDA yang digunakan PyTorch: {torch.version.cuda}")
else:
    print(f" GPU tidak terdeteksi. PyTorch masih akan berjalan di CPU.")