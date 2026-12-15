import io
import logging

import numpy as np
from PIL import Image

from app.config import CLASS_NAMES
from app.model import TempeClassifier


def create_dummy_image_bytes(format="JPEG", size=(224, 224)):
    img = Image.new("RGB", size, color=(120, 90, 60))
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    buffer.seek(0)
    return buffer.read()


def test_predict_logs_class_index_and_outputs(caplog):
    class FakeSession:
        def run(self, output_names, inputs):
            return [np.array([[0.1, 0.2, 0.6, 0.1]], dtype=np.float32)]

    classifier = TempeClassifier.__new__(TempeClassifier)
    classifier.session = FakeSession()
    classifier.input_name = "input"
    classifier.output_name = "output"
    classifier._preprocess = lambda image_bytes: np.zeros((1, 224, 224, 3))

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        result = classifier.predict(b"image")

    expected_class = CLASS_NAMES[2]
    log_message = next(
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error" and "Prediksi model:" in record.getMessage()
    )
    assert result["predicted_class"] == expected_class
    assert "index=2" in log_message
    assert f"class_name={expected_class!r}" in log_message
    assert "(0," in log_message
    assert "(3," in log_message


class TestPredictEndpoint:

    def test_predict_success(self, client, valid_headers):
        image_bytes = create_dummy_image_bytes()
        files = {"file": ("test.jpg", image_bytes, "image/jpeg")}

        response = client.post("/predict", headers=valid_headers, files=files)

        assert response.status_code == 200
        data = response.json()
        assert "predicted_class" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "processing_time_ms" in data
        assert data["predicted_class"] in [
            "busuk", "matang", "mentah", "setengah_matang"
        ]
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_missing_api_key(self, client):
        image_bytes = create_dummy_image_bytes()
        files = {"file": ("test.jpg", image_bytes, "image/jpeg")}

        response = client.post("/predict", files=files)

        assert response.status_code == 422

    def test_predict_invalid_api_key(self, client, invalid_headers):
        image_bytes = create_dummy_image_bytes()
        files = {"file": ("test.jpg", image_bytes, "image/jpeg")}

        response = client.post("/predict", headers=invalid_headers, files=files)

        assert response.status_code == 401
        assert response.json()["detail"] == "API Key tidak valid"

    def test_predict_invalid_file_type(self, client, valid_headers):
        files = {"file": ("test.txt", b"not an image", "text/plain")}

        response = client.post("/predict", headers=valid_headers, files=files)

        assert response.status_code == 400
        assert "JPG/PNG" in response.json()["detail"]

    def test_predict_empty_file(self, client, valid_headers):
        files = {"file": ("empty.jpg", b"", "image/jpeg")}

        response = client.post("/predict", headers=valid_headers, files=files)

        assert response.status_code == 400
        assert "kosong" in response.json()["detail"].lower()

    def test_predict_corrupted_image(self, client, valid_headers):
        files = {
            "file": ("corrupt.jpg", b"this is not a real jpg content", "image/jpeg")
        }

        response = client.post("/predict", headers=valid_headers, files=files)

        assert response.status_code == 400
        assert "tidak valid" in response.json()["detail"].lower()

    def test_predict_file_too_large(self, client, valid_headers):
        large_bytes = b"0" * (6 * 1024 * 1024)
        files = {"file": ("large.jpg", large_bytes, "image/jpeg")}

        response = client.post("/predict", headers=valid_headers, files=files)

        assert response.status_code == 400
        assert "maksimal" in response.json()["detail"].lower()

    def test_predict_probabilities_sum_to_one(self, client, valid_headers):
        image_bytes = create_dummy_image_bytes()
        files = {"file": ("test.jpg", image_bytes, "image/jpeg")}

        response = client.post("/predict", headers=valid_headers, files=files)
        data = response.json()

        total_prob = sum(data["probabilities"].values())
        assert abs(total_prob - 1.0) < 0.05
