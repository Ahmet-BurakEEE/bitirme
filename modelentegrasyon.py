#!/usr/bin/env python3
"""best.pt YOLO modelini kamera görüntüsü üzerinde çalıştıran entegrasyon modülü."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from log import logger_al

VARSAYILAN_MODEL_YOLU = Path("/home/user/Desktop/Bitirme_Projesi/fire_smoke_v2_final/best.pt")
YEREL_MODEL_YOLU = Path(__file__).resolve().parent / "best.pt"
ALEV_ANAHTAR_KELIMELERI = ("fire", "flame", "alev", "ates", "ateş")


def alev_sinifi_mi(sinif_adi: str) -> bool:
    """'Fire', 'fire_flame', 'ates' gibi sınıf adlarını alev olarak kabul eder."""
    ad = sinif_adi.lower()
    return any(kelime in ad for kelime in ALEV_ANAHTAR_KELIMELERI)


def model_yolu_bul(ozel_yol: Optional[str] = None) -> Path:
    """Öncelik sırasına göre geçerli best.pt model yolunu döndürür."""
    if ozel_yol:
        return Path(ozel_yol)
    env_yol = os.environ.get("FIRE_MODEL_PATH")
    if env_yol:
        return Path(env_yol)
    if YEREL_MODEL_YOLU.exists():
        return YEREL_MODEL_YOLU
    return VARSAYILAN_MODEL_YOLU


class FireModelEntegrasyon:
    """YOLOv8 best.pt modelini yükler ve kareler üzerinde ateş tespiti yapar."""

    def __init__(
        self,
        model_yolu: Optional[str] = None,
        conf_esigi: float = 0.40,
        iou_esigi: float = 0.45,
        img_boyutu: int = 640,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logger_al("ModelEntegrasyon")
        self.model_yolu = model_yolu_bul(model_yolu)
        self.conf_esigi = conf_esigi
        self.iou_esigi = iou_esigi
        self.img_boyutu = img_boyutu
        self.model: Any = None
        self.hazir: bool = False
        self.alev_sinif_idleri: Set[int] = set()

    def yukle(self) -> bool:
        """Modeli güvenli şekilde belleğe yükler; hata olursa sistemi çökertmez."""
        if not self.model_yolu.exists():
            self.logger.error("Model dosyasi bulunamadi: %s", self.model_yolu)
            self.hazir = False
            return False

        try:
            from ultralytics import YOLO

            self.logger.info("YOLO modeli yukleniyor: %s", self.model_yolu)
            self.model = YOLO(str(self.model_yolu))
            self.logger.info("YOLO modeli basariyla yuklendi. Siniflar: %s", self.model.names)
        except Exception as hata:
            self.logger.error("YOLO modeli yuklenirken hata olustu: %s", hata)
            self.hazir = False
            return False

        self.alev_sinif_idleri = {
            int(cls_id) for cls_id, ad in self.model.names.items() if alev_sinifi_mi(str(ad))
        }
        if not self.alev_sinif_idleri:
            self.logger.error(
                "Modelde alev sinifi bulunamadi! Siniflar: %s. "
                "ALEV_ANAHTAR_KELIMELERI listesini modelin sinif adlarina gore guncelleyin.",
                self.model.names,
            )
            self.hazir = False
            return False

        self.logger.info(
            "Alev olarak kabul edilen siniflar: %s",
            {i: self.model.names[i] for i in sorted(self.alev_sinif_idleri)},
        )
        self.hazir = True
        return True

    def tahmin_et(self, frame: np.ndarray) -> Tuple[bool, List[Dict[str, Any]], float]:
        """
        Tek bir kamera karesi üzerinde best.pt çalıştırır.

        Dönüş: (alev_var, alev_kutulari, en_yuksek_guven)
        """
        if not self.hazir or self.model is None or frame is None:
            return False, [], 0.0

        try:
            sonuclar = self.model.predict(
                source=frame,
                conf=self.conf_esigi,
                iou=self.iou_esigi,
                imgsz=self.img_boyutu,
                verbose=False,
            )
        except Exception as hata:
            self.logger.error("YOLO tahmin hatasi: %s", hata)
            return False, [], 0.0

        if not sonuclar:
            return False, [], 0.0

        kutular = sonuclar[0].boxes
        if kutular is None or len(kutular) == 0:
            return False, [], 0.0

        alev_kutulari: List[Dict[str, Any]] = []
        en_yuksek_guven = 0.0

        for box in kutular:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if cls_id not in self.alev_sinif_idleri:
                continue
            sinif_adi = str(self.model.names.get(cls_id, cls_id)).lower()

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            alev_kutulari.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "conf": conf,
                    "label": sinif_adi,
                }
            )
            if conf > en_yuksek_guven:
                en_yuksek_guven = conf

        return len(alev_kutulari) > 0, alev_kutulari, en_yuksek_guven
