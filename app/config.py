import os
from dotenv import load_dotenv

load_dotenv()

# ==========================
# Model Configuration
# ==========================
MODEL_PATH = os.getenv("MODEL_PATH", "models/model_mobilenetv2.onnx")
IMG_SIZE = (224, 224)

# Pilih salah satu: "mobilenet"
ARCHITECTURE = os.getenv("ARCHITECTURE", "mobilenetv2")

# Urutan HARUS sama persis dengan urutan folder saat training
# (biasanya alphabetical dari ImageDataGenerator / image_dataset_from_directory)
CLASS_NAMES = [
    "Fase Fermentasi Optimal (36-50 jam)",     # 0: Matang
    "Fase Awal Fermentasi (0-24 jam)",         # 1: Mentah
    "Fase Fermentasi Lanjut (Diatas 50 jam)",  # 2: Over-Fermented
    "Fase Pertumbuhan Miselium (24-36 jam)",   # 3: Setengah Matang
]
# ==========================
# Upload Validation
# ==========================
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", 5))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# ==========================
# CORS Configuration
# ==========================
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://localhost:3000"
).split(",")

# ==========================
# Security
# ==========================
API_KEY = os.getenv("API_KEY", "default-key-please-change")

# ==========================
# Environment
# ==========================
ENV = os.getenv("ENV", "development")
