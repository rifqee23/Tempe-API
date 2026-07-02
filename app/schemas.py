from pydantic import BaseModel
from typing import Dict


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    is_model_loaded: bool
