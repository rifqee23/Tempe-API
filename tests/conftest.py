import os
import pytest
from fastapi.testclient import TestClient

os.environ["API_KEY"] = "test-api-key-123"
os.environ["ENV"] = "development"
os.environ["MAX_FILE_SIZE_MB"] = "5"

from app.main import app

VALID_API_KEY = "test-api-key-123"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def valid_headers():
    return {"X-API-Key": VALID_API_KEY}


@pytest.fixture
def invalid_headers():
    return {"X-API-Key": "wrong-key"}


@pytest.fixture
def sample_image_bytes():
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "sample_tempe.jpg"
    )
    with open(fixture_path, "rb") as f:
        return f.read()
