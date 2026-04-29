"""
model_utils.py — โหลด / cache โมเดล และ utility สำหรับ prediction

การปรับปรุง:
  - โหลดโมเดลครั้งเดียวแล้ว cache ใน memory (ไม่ต้องอ่าน disk ทุก request)
  - Validate ค่า feature (NaN, Inf, จำนวนไม่ตรง) ก่อน predict
  - Confidence Zone 3 ระดับ: SAFE / BORDERLINE / DANGER
  - Top-5 contributing features (ใช้ feature_importances_ จาก sklearn)
"""

import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)

# ── In-memory cache ─────────────────────────────────────────────────────────
_model = None
_scaler = None
_model_loaded = False   # True แม้โมเดลไม่มีไฟล์ (เพื่อไม่ต้อง scan ซ้ำ)


def _find_model_pair():
    """หา model.pkl / scaler.pkl จาก secom web/models หรือโฟลเดอร์โปรเจกต์"""
    candidates = [
        os.path.join(BASE_DIR, "models"),
        ROOT_DIR,
    ]
    for folder in candidates:
        model_path = os.path.join(folder, "model.pkl")
        scaler_path = os.path.join(folder, "scaler.pkl")
        if os.path.isfile(model_path) and os.path.isfile(scaler_path):
            return model_path, scaler_path
    return None, None


def load_assets(force_reload: bool = False):
    """
    โหลด model + scaler แล้ว cache ไว้ใน memory
    - force_reload=True: บังคับโหลดใหม่จาก disk
    - คืน (model, scaler) หรือ (None, None) ถ้าหาไฟล์ไม่เจอ
    """
    global _model, _scaler, _model_loaded

    if not force_reload and _model_loaded:
        return _model, _scaler

    model_path, scaler_path = _find_model_pair()
    if not model_path:
        _model_loaded = True  # ไม่มีไฟล์ → หยุดหาซ้ำ
        _model, _scaler = None, None
        return None, None

    try:
        _model = joblib.load(model_path)
        _scaler = joblib.load(scaler_path)
        _model_loaded = True
        logger.info("Model loaded from %s", model_path)
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        _model, _scaler = None, None
        _model_loaded = True

    return _model, _scaler


def get_model_info() -> dict:
    """คืนข้อมูลโมเดลสำหรับ /info endpoint"""
    model, scaler = load_assets()
    if model is None:
        return {"model_ready": False, "n_features": None, "model_type": None}
    n = getattr(scaler, "n_features_in_", None)
    model_type = type(model).__name__
    return {
        "model_ready": True,
        "n_features": int(n) if n is not None else None,
        "model_type": model_type,
    }


# ── Confidence Zone ──────────────────────────────────────────────────────────
ZONE_SAFE_MAX = 30.0       # < 30%  → SAFE
ZONE_BORDERLINE_MAX = 60.0 # 30-60% → BORDERLINE
# > 60% → DANGER


def _confidence_zone(prob_pct: float) -> str:
    if prob_pct < ZONE_SAFE_MAX:
        return "SAFE"
    if prob_pct < ZONE_BORDERLINE_MAX:
        return "BORDERLINE"
    return "DANGER"


# ── Feature Importance ───────────────────────────────────────────────────────
def _top_features(model, n_top: int = 5) -> Optional[list]:
    """
    คืน list ของ {feature_index, importance} สำหรับ top-N features
    รองรับ RandomForest, GradientBoosting, XGBoost, และ tree-based อื่นๆ
    """
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        # Logistic Regression
        coef = getattr(model, "coef_", None)
        if coef is not None:
            importances = np.abs(coef[0])
        else:
            return None

    idx = np.argsort(importances)[::-1][:n_top]
    return [
        {"feature_index": int(i), "importance": round(float(importances[i]), 6)}
        for i in idx
    ]


# ── Input Validation ─────────────────────────────────────────────────────────
def _validate_features(features: list, expected_n: Optional[int]) -> Optional[str]:
    """คืน error message ถ้า validate ไม่ผ่าน หรือ None ถ้าผ่าน"""
    if not features:
        return "Feature array is empty."
    if expected_n is not None and len(features) != expected_n:
        return (
            f"Expected {expected_n} features but got {len(features)}. "
            "กรุณาส่งค่า feature ให้ครบตามจำนวนที่ใช้ตอน train"
        )
    arr = np.array(features, dtype=float)
    n_nan = int(np.sum(np.isnan(arr)))
    n_inf = int(np.sum(np.isinf(arr)))
    if n_inf > 0:
        return f"พบค่า Infinity {n_inf} ตำแหน่ง — กรุณาตรวจสอบข้อมูล"
    if n_nan > 0:
        # แจ้งเตือน (warning) แต่ไม่ block — fillna(0) เหมือนเดิม
        pass
    return None


# ── Core Predict ─────────────────────────────────────────────────────────────
def predict_wafer(features: list) -> dict:
    """Single sample prediction พร้อม confidence zone + top features"""
    model, scaler = load_assets()
    if model is None:
        return {
            "error": "Model files not found",
            "hint": (
                f"Train notebook และ save model.pkl + scaler.pkl ไว้ที่ "
                f"{ROOT_DIR} หรือ {os.path.join(BASE_DIR, 'models')}"
            ),
        }

    n_expected = getattr(scaler, "n_features_in_", None)
    err = _validate_features(features, n_expected)
    if err:
        return {"error": err}

    df = pd.DataFrame([features]).fillna(0)
    try:
        scaled = scaler.transform(df)
        prediction = model.predict(scaled)[0]
        prob = float(model.predict_proba(scaled)[0][1])
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        return {"error": f"Prediction failed: {exc}"}

    prob_pct = prob * 100
    zone = _confidence_zone(prob_pct)
    n_nan = int(df.isnull().sum().sum())

    result = {
        "status": "FAIL" if prediction == 1 else "PASS",
        "fail_chance": f"{prob_pct:.2f}%",
        "fail_probability": round(prob, 6),
        "confidence_zone": zone,
    }
    if n_nan > 0:
        result["data_warning"] = f"พบค่าว่าง (NaN) {n_nan} ตำแหน่ง ถูกแทนด้วย 0 อัตโนมัติ"

    top = _top_features(model)
    if top:
        result["top_features"] = top

    return result


def predict_wafer_batch(df: pd.DataFrame) -> dict:
    """Batch prediction — one row per wafer sample"""
    model, scaler = load_assets()
    if model is None:
        return {
            "error": "Model files not found",
            "hint": (
                f"Train notebook และ save model.pkl + scaler.pkl ไว้ที่ "
                f"{ROOT_DIR} หรือ {os.path.join(BASE_DIR, 'models')}"
            ),
        }

    n = getattr(scaler, "n_features_in_", None)
    if n is None:
        return {"error": "Scaler does not expose feature count"}

    num = df.select_dtypes(include=[np.number])

    # If column count doesn't match, the CSV might have a header row that
    # pandas interpreted as data (header=None case) or extra columns.
    # Also try re-reading with all columns forced to numeric.
    if num.shape[1] != n and df.shape[1] == n:
        # All columns exist but some weren't detected as numeric — coerce
        num = df.apply(pd.to_numeric, errors="coerce")

    if num.shape[1] != n:
        return {
            "error": "Feature column count does not match the model",
            "expected": int(n),
            "got": int(num.shape[1]),
            "hint": "CSV ต้องมีจำนวน column numeric เท่ากับที่ใช้ตอน train",
        }
    if num.shape[0] == 0:
        return {"error": "ไม่มีแถวข้อมูลให้ predict"}

    # Force column names to integer indices (0..n-1) to match training schema.
    # This prevents sklearn's "Feature names should match" warning/error
    # when CSVs have named header columns.
    num.columns = list(range(num.shape[1]))

    n_nan_total = int(num.isnull().sum().sum())
    num_filled = num.fillna(0)

    try:
        scaled = scaler.transform(num_filled)
        pred = model.predict(scaled)
        proba = model.predict_proba(scaled)[:, 1]
    except Exception as exc:
        return {"error": f"Prediction failed: {exc}"}

    results = []
    zone_counts = {"SAFE": 0, "BORDERLINE": 0, "DANGER": 0}
    for i in range(len(num)):
        prob_pct = float(proba[i]) * 100
        zone = _confidence_zone(prob_pct)
        zone_counts[zone] += 1
        results.append(
            {
                "row": i,
                "status": "FAIL" if pred[i] == 1 else "PASS",
                "fail_chance": f"{prob_pct:.2f}%",
                "fail_probability": round(float(proba[i]), 6),
                "confidence_zone": zone,
            }
        )

    out = {
        "results": results,
        "count": len(results),
        "summary": {
            "pass_count": int(np.sum(pred == 0)),
            "fail_count": int(np.sum(pred == 1)),
            "zone_safe": zone_counts["SAFE"],
            "zone_borderline": zone_counts["BORDERLINE"],
            "zone_danger": zone_counts["DANGER"],
        },
    }
    if n_nan_total > 0:
        out["data_warning"] = f"พบค่าว่าง (NaN) รวม {n_nan_total} cell ถูกแทนด้วย 0 อัตโนมัติ"
    return out
