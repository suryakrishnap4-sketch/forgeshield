from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="ForgeShield API", version="0.8.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "ForgeShield", "version": "0.8.0"}


@app.post("/analyze")
async def analyze_dummy(file: UploadFile = File(...)) -> dict:
    return {
        "filename": file.filename,
        "fields": {"vendor": "AP MART", "date": "2026-12-10", "total": 250.0},
        "rule_flags": {"valid_date": True, "not_future_date": True, "valid_total": True},
        "heatmap_base64": "",
        "risk_score": 0.12,
        "reasons": [],
        "timings_ms": {"total_ms": 1.0},
    }