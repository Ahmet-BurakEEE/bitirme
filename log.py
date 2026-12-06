#!/usr/bin/env python3
"""
Merkezi loglama modülü.

Tüm modüller `logger_al("ModulAdi")` ile logger alır. Loglar hem konsola
hem de dönen (rotating) bir log dosyasına yazılır. Log klasörü
oluşturulamazsa sistem çökmez, yalnızca konsola yazmaya devam eder.

Log klasörü: FIRE_LOG_DIR ortam değişkeni, yoksa bu dosyanın yanındaki logs/
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

ANA_LOGGER_ADI = "AtesTespit"
LOG_DOSYA_ADI = "ates_tespit.log"
LOG_FORMATI = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
TARIH_FORMATI = "%Y-%m-%d %H:%M:%S"
MAKS_DOSYA_BOYUTU = 5 * 1024 * 1024  # 5 MB
YEDEK_DOSYA_SAYISI = 5

_yapilandirildi = False


def log_klasoru() -> Path:
    """Logların yazılacağı klasörü döndürür."""
    env_yol = os.environ.get("FIRE_LOG_DIR")
    if env_yol:
        return Path(env_yol)
    return Path(__file__).resolve().parent / "logs"


def _yapilandir(seviye: int) -> None:
    """Ana logger'a konsol ve dosya handler'larını bir kez ekler."""
    global _yapilandirildi
    if _yapilandirildi:
        return

    ana = logging.getLogger(ANA_LOGGER_ADI)
    ana.setLevel(seviye)
    ana.propagate = False
    bicim = logging.Formatter(LOG_FORMATI, datefmt=TARIH_FORMATI)

    konsol = logging.StreamHandler(sys.stdout)
    konsol.setFormatter(bicim)
    ana.addHandler(konsol)

    try:
        klasor = log_klasoru()
        klasor.mkdir(parents=True, exist_ok=True)
        dosya = RotatingFileHandler(
            klasor / LOG_DOSYA_ADI,
            maxBytes=MAKS_DOSYA_BOYUTU,
            backupCount=YEDEK_DOSYA_SAYISI,
            encoding="utf-8",
        )
        dosya.setFormatter(bicim)
        ana.addHandler(dosya)
    except Exception as hata:
        ana.warning("Log dosyasi acilamadi (%s). Yalnizca konsola yaziliyor.", hata)

    _yapilandirildi = True


def logger_al(ad: Optional[str] = None, seviye: int = logging.INFO) -> logging.Logger:
    """
    Modül için logger döndürür.

    Örnek: logger_al("MainPipeline") -> "AtesTespit.MainPipeline"
    """
    _yapilandir(seviye)
    if not ad:
        return logging.getLogger(ANA_LOGGER_ADI)
    return logging.getLogger(f"{ANA_LOGGER_ADI}.{ad}")
