import os

MODEL_PATH = os.getenv("MODEL_PATH", "models/model_efficientnetb0.onnx")
IMG_SIZE = (224, 224)

ARCHITECTURE = os.getenv("ARCHITECTURE", "efficientnet")

CLASS_NAMES = ["busuk", "matang", "mentah", "setengah_matang"]

MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", 5))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://localhost:3000"
).split(",")
