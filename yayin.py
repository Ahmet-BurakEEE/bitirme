#!/usr/bin/env python3
"""
Tarayıcıdan izlenebilen canlı görüntü yayını (MJPEG).

Pencere (cv2.imshow) açılamayan ortamlarda, örneğin Docker içinde,
mavi kutulu görüntüyü http://<adres>:<port> üzerinden gösterir.
Ek kütüphane gerektirmez: Python'un kendi http.server modülünü kullanır.
"""

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

SAYFA_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ates Tespit - Canli Goruntu</title>
<style>
  body { margin: 0; background: #111; color: #eee; font-family: sans-serif; text-align: center; }
  h1 { font-size: 20px; font-weight: 600; margin: 16px 0 12px; }
  img { max-width: 100%; height: auto; border: 1px solid #333; }
</style>
</head>
<body>
<h1>Ates Tespit - Canli Goruntu</h1>
<img src="/stream" alt="Canli kamera goruntusu">
</body>
</html>
"""


class WebYayini:
    """Son işlenen kareyi JPEG'e çevirip bağlı tarayıcılara akıtır."""

    def __init__(self, port: int, logger: logging.Logger, jpeg_kalitesi: int = 80) -> None:
        self.port = port
        self.logger = logger
        self._jpeg_parametreleri = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_kalitesi)]
        self._kosul = threading.Condition()
        self._son_jpeg: Optional[bytes] = None
        self._kare_no: int = 0
        self._calisiyor: bool = False
        self._sunucu: Optional[ThreadingHTTPServer] = None

    def baslat(self) -> bool:
        """Sunucuyu arka planda başlatır; port kullanılıyorsa sistemi çökertmeden False döner."""
        yayin = self

        class _Istekci(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server arayüzü)
                if self.path in ("/", "/index.html"):
                    govde = SAYFA_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(govde)))
                    self.end_headers()
                    self.wfile.write(govde)
                elif self.path == "/stream":
                    yayin._akit(self)
                else:
                    self.send_error(404)

            def log_message(self, *args) -> None:  # Her isteği konsola basmasın
                pass

        try:
            self._sunucu = ThreadingHTTPServer(("0.0.0.0", self.port), _Istekci)
        except OSError as hata:
            self.logger.error("Web yayini baslatilamadi (port %d): %s", self.port, hata)
            return False

        self._sunucu.daemon_threads = True
        self._calisiyor = True
        threading.Thread(target=self._sunucu.serve_forever, daemon=True).start()
        self.logger.info(
            "Web yayini acik: tarayicida http://localhost:%d (ayni agdaki baska cihazdan "
            "http://<jetson-ip>:%d)",
            self.port,
            self.port,
        )
        return True

    def kare_guncelle(self, frame: np.ndarray) -> None:
        """Yayınlanacak son kareyi günceller."""
        if not self._calisiyor or frame is None:
            return
        basarili, tampon = cv2.imencode(".jpg", frame, self._jpeg_parametreleri)
        if not basarili:
            return
        with self._kosul:
            self._son_jpeg = tampon.tobytes()
            self._kare_no += 1
            self._kosul.notify_all()

    def _akit(self, istek: BaseHTTPRequestHandler) -> None:
        """Bir tarayıcıya kareleri multipart MJPEG olarak sürekli gönderir."""
        istek.send_response(200)
        istek.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        istek.send_header("Cache-Control", "no-cache, private")
        istek.send_header("Pragma", "no-cache")
        istek.end_headers()

        son_gonderilen = -1
        try:
            while self._calisiyor:
                with self._kosul:
                    self._kosul.wait_for(
                        lambda: self._kare_no != son_gonderilen or not self._calisiyor,
                        timeout=1.0,
                    )
                    if self._son_jpeg is None or self._kare_no == son_gonderilen:
                        continue
                    jpeg = self._son_jpeg
                    son_gonderilen = self._kare_no

                istek.wfile.write(
                    b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # Tarayıcı sekmesi kapatıldı

    def durdur(self) -> None:
        """Sunucuyu ve açık akışları kapatır."""
        if not self._calisiyor:
            return
        self._calisiyor = False
        with self._kosul:
            self._kosul.notify_all()
        if self._sunucu is not None:
            self._sunucu.shutdown()
            self._sunucu.server_close()
        self.logger.info("Web yayini kapatildi.")
