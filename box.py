#!/usr/bin/env python3
"""Tespit edilen alevleri görüntü üzerinde mavi kare içine alma modülü."""

from typing import Any, Dict, List

import cv2
import numpy as np

# OpenCV renk formatı BGR olduğundan Mavi = (255, 0, 0)
MAVI_RENK = (255, 0, 0)
BEYAZ_RENK = (255, 255, 255)


def alev_kutusu_ciz(
    frame: np.ndarray,
    tespitler: List[Dict[str, Any]],
    kopyala: bool = False,
) -> np.ndarray:
    """
    Tespit edilen alev koordinatlarını mavi dikdörtgen ve etiketle çizer.

    Beklenen tespit öğesi: {"x1": int, "y1": int, "x2": int, "y2": int, "conf": float, "label": str}
    """
    if frame is None:
        return frame

    cikti = frame.copy() if kopyala else frame

    for tespit in tespitler:
        x1 = int(tespit["x1"])
        y1 = int(tespit["y1"])
        x2 = int(tespit["x2"])
        y2 = int(tespit["y2"])
        conf = float(tespit.get("conf", 0.0))

        # Mavi çerçeve
        cv2.rectangle(cikti, (x1, y1), (x2, y2), MAVI_RENK, 2)

        etiket = f"ALEV %{int(conf * 100)}"
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        etiket_ust = max(0, y1 - th - 10)
        cv2.rectangle(cikti, (x1, etiket_ust), (x1 + tw + 8, y1), MAVI_RENK, -1)
        cv2.putText(
            cikti,
            etiket,
            (x1 + 4, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            BEYAZ_RENK,
            2,
        )

    return cikti
