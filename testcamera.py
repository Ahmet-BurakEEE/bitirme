#!/usr/bin/env python3
"""USB kamera görüntü kontrol ve durum loglama betiği."""

import argparse
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

LOG_DOSYASI = Path(__file__).resolve().parent / "camera_test.log"


def logger_olustur(log_yolu: Path) -> logging.Logger:
    """Hem terminale hem de log dosyasına yazan logger döndürür."""
    logger = logging.getLogger("CameraTest")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    bicim = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    dosya_handler = logging.FileHandler(log_yolu, encoding="utf-8")
    dosya_handler.setFormatter(bicim)

    konsol_handler = logging.StreamHandler(sys.stdout)
    konsol_handler.setFormatter(bicim)

    logger.addHandler(dosya_handler)
    logger.addHandler(konsol_handler)
    return logger


def kamera_ac(index: int, fourcc: Optional[str] = None) -> cv2.VideoCapture:
    """İşletim sistemine uygun backend ile kamerayı açar."""
    if platform.system() == "Linux":
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(index)

    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def tek_cihaz_test_et(
    index: int,
    fourcc: Optional[str],
    deneme_sayisi: int = 5,
    goster: bool = False,
) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """Belirtilen kamera indeksinden geçerli kare alınıp alınamadığını dener."""
    cap = kamera_ac(index, fourcc=fourcc)
    if not cap.isOpened():
        cap.release()
        return False, None

    try:
        for _ in range(deneme_sayisi):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                yukseklik, genislik = frame.shape[:2]
                if goster:
                    cv2.imshow(f"Kamera Test (/dev/video{index})", frame)
                    cv2.waitKey(1000)
                    cv2.destroyAllWindows()
                return True, (genislik, yukseklik)
            time.sleep(0.1)
    finally:
        cap.release()

    return False, None


def kamera_durumu_kontrol_et(
    logger: logging.Logger,
    indeksler: List[int],
    goster: bool = False,
) -> Tuple[bool, bool]:
    """
    Kameradan görüntü alınıp alınamadığını kontrol eder.

    Dönüş: (goruntuvardurumu, goruntuyokdurumu)
    """
    formatlar = [None, "YUYV", "MJPG"] if platform.system() == "Linux" else [None]

    for idx in indeksler:
        if platform.system() == "Linux" and not os.path.exists(f"/dev/video{idx}"):
            logger.info("/dev/video%d bulunamadı, atlanıyor.", idx)
            continue

        for fmt in formatlar:
            fmt_adi = fmt if fmt else "Varsayılan"
            basarili, cozunurluk = tek_cihaz_test_et(idx, fmt, goster=goster)
            if basarili and cozunurluk is not None:
                goruntuvardurumu = True
                goruntuyokdurumu = False
                logger.info(
                    "goruntuvardurumu=AKTİF (True) | goruntuyokdurumu=PASİF (False) | "
                    "Cihaz: video%d | Format: %s | Çözünürlük: %dx%d",
                    idx,
                    fmt_adi,
                    cozunurluk[0],
                    cozunurluk[1],
                )
                return goruntuvardurumu, goruntuyokdurumu

    goruntuvardurumu = False
    goruntuyokdurumu = True
    logger.error(
        "goruntuvardurumu=PASİF (False) | goruntuyokdurumu=AKTİF (True) | "
        "Taranan indekslerden (%s) geçerli kamera görüntüsü alınamadı.",
        ", ".join(map(str, indeksler)),
    )
    return goruntuvardurumu, goruntuyokdurumu


def main() -> int:
    parser = argparse.ArgumentParser(description="USB kamera görüntü durumu kontrol aracı")
    parser.add_argument(
        "--index",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Kontrol edilecek kamera indeksleri (varsayılan: 0 1 2)",
    )
    parser.add_argument(
        "--izle",
        action="store_true",
        help="Sürekli izleme modunda her 2 saniyede bir kontrol yapar",
    )
    parser.add_argument(
        "--goster",
        action="store_true",
        help="Görüntü alındığında 1 saniye önizleme penceresi açar",
    )
    args = parser.parse_args()

    logger = logger_olustur(LOG_DOSYASI)
    logger.info("Kamera kontrolü başlatıldı. Log dosyası: %s", LOG_DOSYASI)

    if not args.izle:
        goruntuvardurumu, _ = kamera_durumu_kontrol_et(
            logger, args.index, goster=args.goster
        )
        return 0 if goruntuvardurumu else 1

    try:
        while True:
            kamera_durumu_kontrol_et(logger, args.index, goster=False)
            time.sleep(2.0)
    except KeyboardInterrupt:
        logger.info("Kamera izleme kullanıcı tarafından durduruldu.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
