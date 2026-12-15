import io
import logging
import time

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from app.config import MODEL_PATH, IMG_SIZE, CLASS_NAMES

logger = logging.getLogger("uvicorn.error")


class TempeClassifier:
    def __init__(self, model_path: str = MODEL_PATH):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.verify()
            image = Image.open(io.BytesIO(image_bytes))
        except (UnidentifiedImageError, OSError):
            raise ValueError("File gambar tidak valid atau korup")

        image = image.convert("RGB").resize(IMG_SIZE)
        arr = np.array(image, dtype=np.float32)

        # MobileNetV2 preprocess_input: skala piksel ke rentang [-1, 1]
        arr = arr / 127.5 - 1.0
        arr = np.expand_dims(arr, axis=0)  # (1, 224, 224, 3)
        return arr

    def predict(self, image_bytes: bytes) -> dict:
        start_time = time.perf_counter()

        input_tensor = self._preprocess(image_bytes)

        outputs = self.session.run(
            [self.output_name], {self.input_name: input_tensor}
        )[0][0]

        # Jika layer terakhir Dense(4, activation="softmax"), output sudah
        # berupa probabilitas. Jika logits (tanpa activation), aktifkan:
        # outputs = np.exp(outputs) / np.sum(np.exp(outputs))

        pred_idx = int(np.argmax(outputs))
        confidence = float(outputs[pred_idx])
        predicted_class = CLASS_NAMES[pred_idx]
        class_outputs = [
            (i, CLASS_NAMES[i], round(float(score), 4))
            for i, score in enumerate(outputs)
        ]
        logger.info(
            "Prediksi model: index=%d, class_name=%r, outputs=%s",
            pred_idx,
            predicted_class,
            class_outputs,
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                CLASS_NAMES[i]: round(float(p), 4)
                for i, p in enumerate(outputs)
            },
            "processing_time_ms": round(elapsed_ms, 2)
        }


classifier = TempeClassifier()
