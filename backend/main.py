from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import torch

from backend.model import load_2d_model
from backend.predict import predict_2d_image
from backend.segmentation.router import router as segmentation_router

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_2D_PATH = MODELS_DIR / "NeuroScan_AI_model.pth"

app = FastAPI(title="NeuroScan AI Workstation", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_2d = load_2d_model(str(MODEL_2D_PATH) if MODEL_2D_PATH.exists() and MODEL_2D_PATH.stat().st_size > 0 else None, device=DEVICE)

app.include_router(segmentation_router, prefix="/api/segmentation", tags=["segmentation"])


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model_2d_loaded": MODEL_2D_PATH.exists()}


@app.post("/api/predict")
async def predict_2d(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a valid 2D MRI image file.")
    contents = await file.read()
    return predict_2d_image(contents, model_2d, device=DEVICE)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")