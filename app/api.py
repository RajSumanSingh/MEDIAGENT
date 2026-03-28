"""
api.py
FastAPI backend — REST API for MediAgent.
Run with: uvicorn app.api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import time

from app.agent import analyze_symptoms

app = FastAPI(
    title="MediAgent API",
    description="Autonomous AI symptom analyser powered by LangChain + Gemini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response models ────────────────────────────

class SymptomRequest(BaseModel):
    symptoms: str = Field(..., min_length=5, description="Describe your symptoms")
    age: Optional[int] = Field(None, ge=1, le=120, description="Patient age")
    gender: Optional[str] = Field(None, description="Patient gender")

    model_config = {
        "json_schema_extra": {
            "example": {
                "symptoms": "high fever, severe headache, pain behind eyes, rash",
                "age": 28,
                "gender": "Male",
            }
        }
    }


class AnalysisResponse(BaseModel):
    success: bool
    symptoms: str
    analysis: str
    processing_time_seconds: float
    disclaimer: str


# ─── Routes ───────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "MediAgent",
        "status": "running",
        "docs": "/docs",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: SymptomRequest):
    """
    Analyze patient symptoms using the autonomous AI agent.
    The agent performs multi-step reasoning over the medical knowledge base.
    """
    if not request.symptoms.strip():
        raise HTTPException(status_code=400, detail="Symptoms cannot be empty.")

    start = time.time()
    result = analyze_symptoms(
        symptoms=request.symptoms,
        age=request.age,
        gender=request.gender,
    )
    elapsed = round(time.time() - start, 2)

    return AnalysisResponse(
        success=result["success"],
        symptoms=request.symptoms,
        analysis=result["analysis"],
        processing_time_seconds=elapsed,
        disclaimer=(
            "This is AI-generated information for educational purposes only. "
            "It is NOT a substitute for professional medical advice, diagnosis, or treatment. "
            "Always consult a qualified doctor."
        ),
    )


@app.get("/search")
def search_kb(q: str, top_k: int = 3):
    """Direct search of the medical knowledge base (without agent reasoning)."""
    from app.knowledge_base import search
    results = search(q, top_k=top_k)
    return {"query": q, "results": results}
