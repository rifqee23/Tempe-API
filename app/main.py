from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.model import classifier
from app.schemas import PredictionResponse, HealthResponse
from app.config import (
    ALLOWED_ORIGINS,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    API_KEY,
    ENV,
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Model berhasil dimuat. Input node: {classifier.input_name}")
    print(f"Environment: {ENV}")
    yield
    print("Aplikasi dihentikan.")


app = FastAPI(
    title="Tempe Ripeness Classifier API",
    lifespan=lifespan,
    docs_url=None if ENV == "production" else "/docs",
    redoc_url=None if ENV == "production" else "/redoc",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

def verify_api_key(x_api_key: str = Depends(api_key_header)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid")


@app.get("/", tags=["Root"])
def root():
    return {"message": "Tempe Ripeness Classifier API is running"}


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    return {"status": "ok", "is_model_loaded": classifier.session is not None}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
@limiter.limit("10/minute")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    _: None = Depends(verify_api_key),
):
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
