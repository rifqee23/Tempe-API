from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.model import classifier
from app.schemas import PredictionResponse, HealthResponse
from app.config import ALLOWED_ORIGINS, MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Model berhasil dimuat. Input node: {classifier.input_name}")
    yield
    print("Aplikasi dihentikan.")


app = FastAPI(title="Tempe Ripeness Classifier API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Tempe Ripeness Classifier API is running"}


@app.get("/classes")
def get_classes():
    from app.config import CLASS_NAMES
    return {"classes": CLASS_NAMES}

@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        is_model_loaded=classifier.session is not None
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="File harus berupa gambar JPG/PNG"
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File kosong")

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran file maksimal {MAX_FILE_SIZE_MB}MB"
        )

    try:
        result = classifier.predict(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal memproses gambar: {str(e)}"
        )

    return result
