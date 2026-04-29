-- รันใน phpMyAdmin (XAMPP) หรือ mysql CLI
-- ปรับรหัสผ่าน root ตามเครื่องของคุณ

CREATE DATABASE IF NOT EXISTS secom_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE secom_db;

-- สร้างตาราง prediction_log (v2 — มี confidence_zone และ source)
CREATE TABLE IF NOT EXISTS prediction_log (
  id              INT AUTO_INCREMENT PRIMARY KEY,
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  status          VARCHAR(16) NOT NULL,                  -- PASS / FAIL
  fail_chance     VARCHAR(32) NOT NULL,                  -- "12.34%"
  confidence_zone VARCHAR(16) DEFAULT NULL,              -- SAFE / BORDERLINE / DANGER
  feature_count   INT NOT NULL,
  source          VARCHAR(16) NOT NULL DEFAULT 'single', -- single / batch
  INDEX idx_created      (created_at),
  INDEX idx_status       (status),
  INDEX idx_zone         (confidence_zone)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ถ้าตารางเดิมมีอยู่แล้ว (upgrade จาก v1) ให้รันสองบรรทัดนี้แทน:
-- ALTER TABLE prediction_log ADD COLUMN IF NOT EXISTS confidence_zone VARCHAR(16) DEFAULT NULL;
-- ALTER TABLE prediction_log ADD COLUMN IF NOT EXISTS source VARCHAR(16) NOT NULL DEFAULT 'single';
