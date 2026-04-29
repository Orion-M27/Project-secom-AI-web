"""
models_db.py — ORM model สำหรับ prediction_log

การปรับปรุง:
  - เพิ่ม column confidence_zone (SAFE / BORDERLINE / DANGER)
  - เพิ่ม column source ('single' / 'batch') เพื่อแยกประเภทการ predict
"""

from sqlalchemy import Column, DateTime, Integer, String, func

from app.database import Base


class PredictionLog(Base):
    __tablename__ = "prediction_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, server_default=func.now())
    status = Column(String(16), nullable=False)                   # PASS / FAIL
    fail_chance = Column(String(32), nullable=False)              # "12.34%"
    confidence_zone = Column(String(16), nullable=True)           # SAFE / BORDERLINE / DANGER
    feature_count = Column(Integer, nullable=False)
    source = Column(String(16), nullable=False, server_default="single")  # single / batch
