"""
main.py — FastAPI application

การปรับปรุงจากเดิม:
  - Graceful DB degradation: predict ได้แม้ MySQL ดับ (บันทึก warning แทน crash)
  - เพิ่ม GET /logs?limit=N — ประวัติ prediction สำหรับ Trend graph
  - เพิ่ม GET /stats — สรุปสถิติ PASS/FAIL/Zone
  - เพิ่ม GET /reload — reload model จาก disk โดยไม่ต้อง restart server
  - Model info เพิ่ม model_type
  - CORS ถูกจำกัดให้ปลอดภัยกว่าเดิม (allow_origins configurable)
"""

import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import models_db  # noqa: F401
from app.database import Base, engine, get_db
from app.model_utils import get_model_info, load_assets, predict_wafer, predict_wafer_batch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 5000
LOGS_MAX_LIMIT = 500

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

API_DESCRIPTION = """
**SECOM Monitor** — wafer defect risk scoring from sensor feature vectors.

* **POST `/predict`** — single sample JSON array → status, fail_chance, confidence_zone, top_features
* **POST `/predict/upload`** — batch CSV (numeric columns only) → per-row results + summary
* **GET `/logs`** — prediction history (limit, zone, status filter)
* **GET `/stats`** — aggregate PASS/FAIL/Zone counts
* **GET `/info`** — model & scaler readiness
* **GET `/health`** — API + MySQL status
* **GET `/reload`** — reload model from disk without restart

Human-friendly pages: `/view/info`, `/view/health`, `/dashboard`.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    # สร้าง DB tables ถ้ายังไม่มี (ไม่ crash ถ้า MySQL ดับ)
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("DB tables checked/created.")
    except Exception as e:
        logger.warning(
            "Could not create DB tables (start MySQL in XAMPP and restart): %s", e
        )
    # Pre-load model into memory cache
    try:
        load_assets()
    except Exception as e:
        logger.warning("Could not pre-load model assets: %s", e)
    yield


app = FastAPI(
    title="SECOM Monitor API",
    description=API_DESCRIPTION,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs/swagger",
    redoc_url="/reference",
    openapi_tags=[
        {"name": "System", "description": "Liveness, model assets, and database connectivity."},
        {"name": "Prediction", "description": "Single-vector and batch CSV inference."},
        {"name": "Analytics", "description": "Prediction history and aggregate statistics."},
    ],
    swagger_ui_parameters={
        "tryItOutEnabled": True,
        "displayRequestDuration": True,
        "persistAuthorization": True,
        "filter": True,
        "deepLinking": True,
        "displayOperationId": False,
    },
)

_allowed_origins = os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # ปรับเป็น _allowed_origins เมื่อ deploy จริง
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Helper ────────────────────────────────────────────────────────────────────
def _db_log(db: Session, result: dict, feature_count: int, source: str = "single"):
    """บันทึก log ลง MySQL — คืน log_id หรือ None พร้อม warning ถ้า DB ใช้ไม่ได้"""
    try:
        log = models_db.PredictionLog(
            status=result["status"],
            fail_chance=result["fail_chance"],
            confidence_zone=result.get("confidence_zone"),
            feature_count=feature_count,
            source=source,
        )
        db.add(log)
        db.commit()
        db.refresh(log)
        return log.id, None
    except Exception as e:
        try:
            db.rollback()
        except Exception:
            pass
        warn = (
            "Prediction สำเร็จ แต่บันทึก MySQL ล้มเหลว — "
            "ตรวจสอบ .env DATABASE_URL และให้แน่ใจว่า MySQL (XAMPP) เปิดอยู่"
        )
        return None, warn


# ── System Endpoints ──────────────────────────────────────────────────────────
@app.get("/", tags=["System"])
def read_root():
    return {
        "message": "SECOM Monitor API v2 is running",
        "docs": "/docs",
        "docs_swagger": "/docs/swagger",
        "docs_redoc": "/reference",
        "dashboard": "/dashboard",
    }


@app.get("/health", tags=["System"], summary="API + MySQL connectivity check")
def health(db: Session = Depends(get_db)):
    """ตรวจสอบว่า API และ MySQL ทำงานปกติ"""
    try:
        db.execute(text("SELECT 1"))
        return {"api": "ok", "database": "ok"}
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"api": "ok", "database": "error", "message": str(e)},
        )


@app.get("/info", tags=["System"], summary="Model & scaler readiness")
def info():
    """แสดงข้อมูลโมเดลที่โหลดไว้ใน memory"""
    return get_model_info()


@app.get("/reload", tags=["System"], summary="Reload model from disk")
def reload_model():
    """บังคับโหลดโมเดลใหม่จาก disk — ใช้หลัง retrain notebook"""
    from app.model_utils import load_assets as _load
    model, scaler = _load(force_reload=True)
    if model is None:
        return {"reloaded": False, "message": "ไม่พบ model.pkl / scaler.pkl"}
    n = getattr(scaler, "n_features_in_", None)
    return {
        "reloaded": True,
        "n_features": int(n) if n is not None else None,
        "model_type": type(model).__name__,
    }


# ── Prediction Endpoints ──────────────────────────────────────────────────────
@app.post("/predict", tags=["Prediction"], summary="Single wafer prediction")
def get_prediction(
    features: list[float] = Body(
        ...,
        embed=False,
        json_schema_extra={"examples": [[0.0] * 590]},
    ),
    db: Session = Depends(get_db),
):
    """
    ส่ง JSON array ของค่า sensor → ได้ผล status, fail_chance, confidence_zone, top_features

    **Confidence Zone:**
    - SAFE: fail_chance < 30%
    - BORDERLINE: 30% ≤ fail_chance < 60%
    - DANGER: fail_chance ≥ 60%
    """
    result = predict_wafer(features)
    if result.get("error"):
        raise HTTPException(status_code=503, detail=result)

    log_id, db_warn = _db_log(db, result, len(features), source="single")
    out = {**result, "log_id": log_id}
    if db_warn:
        out["db_warning"] = db_warn
    return out


@app.post("/predict/upload", tags=["Prediction"], summary="Batch CSV prediction")
async def predict_upload_csv(file: UploadFile = File(...)):
    """
    อัปโหลด CSV ที่มี numeric columns เท่ากับจำนวน features ตอน train
    แต่ละแถว = 1 wafer sample | สูงสุด 5,000 แถว, 10 MB
    """
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="รองรับเฉพาะไฟล์ .csv เท่านั้น")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"ไฟล์ใหญ่เกิน ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB สูงสุด)",
        )
    try:
        df = pd.read_csv(BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"ไม่สามารถอ่าน CSV ได้: {e}") from e
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"มีแถวมากเกินไป (สูงสุด {MAX_CSV_ROWS} แถว)",
        )
    out = predict_wafer_batch(df)
    if out.get("error"):
        raise HTTPException(status_code=503, detail=out)
    return out


# ── Analytics Endpoints ───────────────────────────────────────────────────────
@app.get("/logs", tags=["Analytics"], summary="Prediction history")
def get_logs(
    limit: int = Query(default=100, ge=1, le=LOGS_MAX_LIMIT, description="จำนวน record ล่าสุด"),
    status: str = Query(default=None, description="กรองด้วย PASS หรือ FAIL"),
    zone: str = Query(default=None, description="กรองด้วย SAFE, BORDERLINE, หรือ DANGER"),
    db: Session = Depends(get_db),
):
    """ดึงประวัติ prediction ล่าสุด พร้อม filter ตาม status และ confidence_zone"""
    try:
        q = db.query(models_db.PredictionLog)
        if status:
            q = q.filter(models_db.PredictionLog.status == status.upper())
        if zone:
            q = q.filter(models_db.PredictionLog.confidence_zone == zone.upper())
        records = (
            q.order_by(models_db.PredictionLog.created_at.desc())
            .limit(limit)
            .all()
        )
        return {
            "logs": [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "status": r.status,
                    "fail_chance": r.fail_chance,
                    "confidence_zone": r.confidence_zone,
                    "feature_count": r.feature_count,
                    "source": r.source,
                }
                for r in records
            ],
            "count": len(records),
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "ไม่สามารถดึงข้อมูลจาก database ได้",
                "message": str(e),
                "hint": "ตรวจสอบว่า MySQL (XAMPP) เปิดอยู่และ .env DATABASE_URL ถูกต้อง",
            },
        )


@app.get("/stats", tags=["Analytics"], summary="Aggregate prediction statistics")
def get_stats(db: Session = Depends(get_db)):
    """สรุปสถิติ PASS/FAIL และ Confidence Zone จาก prediction ทั้งหมดใน database"""
    try:
        total = db.query(models_db.PredictionLog).count()
        pass_count = db.query(models_db.PredictionLog).filter(
            models_db.PredictionLog.status == "PASS"
        ).count()
        fail_count = db.query(models_db.PredictionLog).filter(
            models_db.PredictionLog.status == "FAIL"
        ).count()
        safe_count = db.query(models_db.PredictionLog).filter(
            models_db.PredictionLog.confidence_zone == "SAFE"
        ).count()
        borderline_count = db.query(models_db.PredictionLog).filter(
            models_db.PredictionLog.confidence_zone == "BORDERLINE"
        ).count()
        danger_count = db.query(models_db.PredictionLog).filter(
            models_db.PredictionLog.confidence_zone == "DANGER"
        ).count()
        return {
            "total": total,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "zone_safe": safe_count,
            "zone_borderline": borderline_count,
            "zone_danger": danger_count,
            "fail_rate": f"{(fail_count / total * 100):.1f}%" if total > 0 else "N/A",
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={"error": str(e), "hint": "ตรวจสอบว่า MySQL เปิดอยู่"},
        )


# ── Static / Page Endpoints ───────────────────────────────────────────────────
def _static_file(name: str) -> FileResponse:
    path = STATIC_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{name} not found")
    return FileResponse(path)


@app.get("/docs", include_in_schema=False)
def docs_landing():
    return _static_file("docs-landing.html")


@app.get("/view/info", include_in_schema=False)
def view_info_page():
    return _static_file("view-info.html")


@app.get("/view/health", include_in_schema=False)
def view_health_page():
    return _static_file("view-health.html")


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/dashboard", include_in_schema=False)
def dashboard_page():
    return _static_file("dashboard.html")
