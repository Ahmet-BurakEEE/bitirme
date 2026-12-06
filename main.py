#!/usr/bin/env python3
"""
Ana boru hattı (pipeline):
1. ROS başlatma (roscore + düğüm)
2. Kamera başlatma (usb_cam / OpenCV yedek ve hata koruması)
3. Ateş tespiti (modelentegrasyon.py + box.py + state.py + log.py)
"""

import argparse
import os
import platform
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from box import alev_kutusu_ciz
from log import logger_al
from modelentegrasyon import FireModelEntegrasyon
from state import AlevDurumu, KameraDurumu, SistemDurumu
from yayin import WebYayini

ROS_DIST_PACKAGES = "/opt/ros/noetic/lib/python3/dist-packages"
if os.path.isdir(ROS_DIST_PACKAGES) and ROS_DIST_PACKAGES not in sys.path:
    sys.path.append(ROS_DIST_PACKAGES)


class PipelineYoneticisi:
    """ROS -> Kamera -> YOLO Ateş Tespiti sırasını güvenli biçimde yönetir."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.logger = logger_al("MainPipeline")
        self.durum = SistemDurumu(
            logger=self.logger,
            alev_onay_kare_sayisi=args.alev_onay_kare,
            alev_birakma_kare_sayisi=args.alev_birakma_kare,
        )
        self.model = FireModelEntegrasyon(
            model_yolu=args.model,
            conf_esigi=args.conf,
            logger=self.logger,
        )

        self._roscore_proc: Optional[subprocess.Popen] = None
        self._usb_cam_proc: Optional[subprocess.Popen] = None
        self._ros_aktif: bool = False
        self._rospy: Any = None
        self._bridge: Any = None
        self._alev_pub: Any = None

        self._kare_kilidi = threading.Lock()
        self._son_kare: Optional[np.ndarray] = None
        self._son_kare_zamani: float = 0.0
        self._opencv_cap: Optional[cv2.VideoCapture] = None
        self._ekran_aktif: bool = False
        self._web: Optional[WebYayini] = None

    # ------------------------------------------------------------------
    # ADIM 1: ROS BAŞLATMA
    # ------------------------------------------------------------------
    def adim1_ros_baslat(self) -> bool:
        """ROS Master'ı (roscore) kontrol eder, gerekirse başlatır ve düğüm açar."""
        self.logger.info("[ADIM 1/3] ROS baslatiliyor...")
        try:
            import rosgraph
            import rospy
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image
            from std_msgs.msg import Bool
        except Exception as hata:
            self.logger.warning(
                "ROS kutuphaneleri yuklenemedi (%s). Sistem ROS olmadan guvenli devam edecek.",
                hata,
            )
            self._ros_aktif = False
            return False

        self._rospy = rospy
        self._bridge = CvBridge()

        try:
            if not rosgraph.is_master_online():
                self.logger.info("roscore aktif degil, baslatiliyor...")
                self._roscore_proc = subprocess.Popen(
                    ["roscore"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                bitis = time.monotonic() + 10.0
                while time.monotonic() < bitis:
                    if rosgraph.is_master_online():
                        break
                    time.sleep(0.3)

            if not rosgraph.is_master_online():
                self.logger.error("roscore 10 saniye icinde ayaga kalkamadi.")
                self._ros_aktif = False
                return False

            rospy.init_node("fire_detection_pipeline", anonymous=True, disable_signals=True)
            self._alev_pub = rospy.Publisher("/fire_detected", Bool, queue_size=5)
            rospy.Subscriber(
                self.args.topic,
                Image,
                self._ros_kamera_callback,
                queue_size=1,
                buff_size=2**24,
            )
            self._ros_aktif = True
            self.logger.info("ROS basariyla baslatildi. Dinlenen topic: %s", self.args.topic)
            return True
        except Exception as hata:
            self.logger.error("ROS baslatilirken hata olustu: %s", hata)
            self._ros_aktif = False
            return False

    def _ros_kamera_callback(self, msg: Any) -> None:
        """ROS kamera topic'inden gelen görüntüyü güvenli şekilde tampona alır."""
        if self._bridge is None:
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            with self._kare_kilidi:
                self._son_kare = frame
                self._son_kare_zamani = time.monotonic()
        except Exception as hata:
            self.durum.kamera_guncelle(False, f"ROS goruntu donusum hatasi: {hata}")

    # ------------------------------------------------------------------
    # ADIM 2: KAMERA BAŞLATMA
    # ------------------------------------------------------------------
    def adim2_kamera_baslat(self) -> None:
        """Kamerayı ROS usb_cam veya OpenCV üzerinden başlatır; yoksa çökmeden loglar."""
        self.logger.info("[ADIM 2/3] Kamera baslatiliyor (kaynak=%s)...", self.args.kaynak)

        if self.args.kaynak == "ros" and self._ros_aktif:
            self._ros_kamera_node_baslat()
            return

        self._opencv_kamera_ac()

    def _ros_kamera_node_baslat(self) -> None:
        """usb_cam düğümünü başlatır; cihaz yoksa sistemi çökertmeden durumu loglar."""
        cihaz = self.args.device
        if platform.system() == "Linux" and not os.path.exists(cihaz):
            self.durum.kamera_guncelle(False, f"Kamera cihazi bulunamadi ({cihaz})")
            return

        try:
            komut = [
                "rosrun",
                "usb_cam",
                "usb_cam_node",
                f"_video_device:={cihaz}",
                "_image_width:=640",
                "_image_height:=480",
                f"_pixel_format:={self.args.pixel_format}",
                f"/usb_cam/image_raw:={self.args.topic}",
            ]
            self._usb_cam_proc = subprocess.Popen(
                komut,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.logger.info("usb_cam_node baslatildi (%s -> %s)", cihaz, self.args.topic)
        except Exception as hata:
            self.durum.kamera_guncelle(False, f"usb_cam_node baslatilamadi: {hata}")

    def _opencv_kamera_ac(self) -> None:
        """OpenCV ile doğrudan kamerayı açmayı dener; başarısız olursa state günceller."""
        cihaz_no = self._cihaz_indeksi_coz(self.args.device)
        if platform.system() == "Linux" and not os.path.exists(f"/dev/video{cihaz_no}"):
            self.durum.kamera_guncelle(False, f"/dev/video{cihaz_no} bulunamadi")
            return

        try:
            if platform.system() == "Linux":
                cap = cv2.VideoCapture(cihaz_no, cv2.CAP_V4L2)
            else:
                cap = cv2.VideoCapture(cihaz_no)

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            if not cap.isOpened():
                cap.release()
                self.durum.kamera_guncelle(False, f"Kamera acilamadi (video{cihaz_no})")
                return

            self._opencv_cap = cap
            self.logger.info("OpenCV kamera acildi (video%d)", cihaz_no)
        except Exception as hata:
            self.durum.kamera_guncelle(False, f"OpenCV kamera acilis hatasi: {hata}")

    @staticmethod
    def _cihaz_indeksi_coz(device: str) -> int:
        if device.isdigit():
            return int(device)
        rakamlar = "".join(ch for ch in device if ch.isdigit())
        return int(rakamlar) if rakamlar else 0

    def _kare_al(self) -> Optional[np.ndarray]:
        """Aktif kaynaktan güvenli şekilde son kareyi döndürür."""
        if self.args.kaynak == "ros" and self._ros_aktif:
            if self._usb_cam_proc is not None and self._usb_cam_proc.poll() is not None:
                self.durum.kamera_guncelle(False, "usb_cam sureci kapandi")
                return None

            with self._kare_kilidi:
                kare = None if self._son_kare is None else self._son_kare.copy()
                kare_zamani = self._son_kare_zamani

            if kare is None or (time.monotonic() - kare_zamani > self.args.kamera_timeout):
                self.durum.kamera_guncelle(False, "ROS kamera topic akisi gelmiyor")
                return None

            self.durum.kamera_guncelle(True, "ROS goruntu akisi aktif")
            return kare

        # OpenCV modu
        if self._opencv_cap is None:
            self._opencv_kamera_ac()
            return None

        try:
            ret, kare = self._opencv_cap.read()
            if not ret or kare is None or kare.size == 0:
                self._opencv_cap.release()
                self._opencv_cap = None
                self.durum.kamera_guncelle(False, "Kameradan kare okunamadi")
                return None

            self.durum.kamera_guncelle(True, "OpenCV goruntu akisi aktif")
            return kare
        except Exception as hata:
            if self._opencv_cap is not None:
                self._opencv_cap.release()
                self._opencv_cap = None
            self.durum.kamera_guncelle(False, f"Kare okuma hatasi: {hata}")
            return None

    # ------------------------------------------------------------------
    # ADIM 3: ATEŞ TESPİTİ BORU HATTI
    # ------------------------------------------------------------------
    def adim3_ates_tespiti_calistir(self) -> int:
        """Modeli yükler ve sürekli ateş tespiti döngüsünü çalıştırır."""
        self.logger.info("[ADIM 3/3] Ates tespiti baslatiliyor...")
        if not self.model.yukle():
            self.logger.error("Model yuklenemedigi icin tespit baslatilamadi.")
            return 1

        self._ekran_aktif = self.args.goster and bool(
            os.environ.get("DISPLAY") or platform.system() != "Linux"
        )
        if self.args.goster and not self._ekran_aktif:
            self.logger.warning("DISPLAY bulunamadi, pencere acilmadan arka planda devam ediliyor.")

        if self.args.web:
            self._web = WebYayini(port=self.args.web_port, logger=self.logger)
            if not self._web.baslat():
                self._web = None

        self.logger.info("Pipeline hazir. Durdurmak icin Ctrl+C veya pencereden 'q' tusuna basin.")

        while True:
            if self._ros_aktif and self._rospy is not None and self._rospy.is_shutdown():
                self.logger.info("ROS kapatildi, pipeline sonlandiriliyor.")
                break

            # Tek bir karedeki hata tüm sistemi durdurmasın: logla ve devam et.
            try:
                if not self._dongu_adimi():
                    break
            except Exception as hata:
                self.logger.error("Dongu hatasi engellendi, sistem devam ediyor: %s", hata)
                time.sleep(0.2)

        return 0

    def _goruntu_goster(self, goruntu: np.ndarray, bekleme_ms: int) -> bool:
        """
        Kareyi web yayınına ve (açıksa) pencereye verir. 'q' basılırsa False döner.

        Pencere desteği olmayan OpenCV'de (örn. Docker) bir kez uyarır ve pencereyi kapatır.
        """
        if self._web is not None:
            self._web.kare_guncelle(goruntu)

        if not self._ekran_aktif:
            return True

        try:
            cv2.imshow("Ates Tespit Pipeline", goruntu)
            return not (cv2.waitKey(bekleme_ms) & 0xFF == ord("q"))
        except cv2.error as hata:
            self._ekran_aktif = False
            self.logger.warning(
                "Pencere acilamadi, bu OpenCV pencere desteklemiyor (%s). "
                "Pencere kapatildi; goruntuyu izlemek icin --web kullanin.",
                str(hata).strip().splitlines()[0][:120],
            )
            return True

    def _dongu_adimi(self) -> bool:
        """Tek bir kareyi işler. Kullanıcı 'q' ile çıkmak isterse False döner."""
        kare = self._kare_al()

        if kare is None or self.durum.kamera_durumu != KameraDurumu.CALISIYOR:
            self._ros_alev_yayinla(False)
            devam = self._goruntu_goster(self._durum_ekrani_olustur(), 100)
            if not self._ekran_aktif:
                time.sleep(0.5)
            return devam

        alev_var, tespitler, en_yuksek_guven = self.model.tahmin_et(kare)
        self.durum.alev_guncelle(
            alev_tespit=alev_var,
            guven=en_yuksek_guven,
            kutu_sayisi=len(tespitler),
        )
        # ROS'a ham kare sonucu değil, art arda karelerle doğrulanmış durum yayınlanır.
        self._ros_alev_yayinla(self.durum.alev_durumu == AlevDurumu.ALEV_VAR)

        if alev_var:
            alev_kutusu_ciz(kare, tespitler)

        if self._ekran_aktif or self._web is not None:
            self._ekran_ustu_durum_yaz(kare)
            return self._goruntu_goster(kare, 1)

        return True

    def _ros_alev_yayinla(self, alev_var: bool) -> None:
        if not self._ros_aktif or self._alev_pub is None:
            return
        try:
            from std_msgs.msg import Bool

            self._alev_pub.publish(Bool(data=alev_var))
        except Exception:
            pass

    def _ekran_ustu_durum_yaz(self, frame: np.ndarray) -> None:
        metin = f"{self.durum.kamera_durumu.value} | {self.durum.alev_durumu.value}"
        renk = (255, 0, 0) if self.durum.alev_durumu.value == "ALEV_VAR" else (0, 200, 0)
        cv2.putText(frame, metin, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, renk, 2)

    def _durum_ekrani_olustur(self) -> np.ndarray:
        ekran = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(
            ekran,
            self.durum.kamera_durumu.value,
            (40, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            ekran,
            "Kamera bekleniyor / sistem guvenli modda...",
            (40, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (220, 220, 220),
            1,
        )
        return ekran

    def temizle(self) -> None:
        """Açılan kamera ve alt süreçleri güvenli biçimde kapatır."""
        self.logger.info("Pipeline kapatiliyor, kaynaklar temizleniyor...")
        if self._web is not None:
            self._web.durdur()
            self._web = None

        if self._opencv_cap is not None:
            self._opencv_cap.release()
            self._opencv_cap = None

        for proc_adi, proc in [
            ("usb_cam", self._usb_cam_proc),
            ("roscore", self._roscore_proc),
        ]:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self.logger.info("%s sureci kapatildi.", proc_adi)

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def calistir(self) -> int:
        """Tüm adımları sırayla çalıştırır; hangi adımda çıkılırsa çıkılsın kaynakları temizler."""
        try:
            self.adim1_ros_baslat()
            self.adim2_kamera_baslat()
            return self.adim3_ates_tespiti_calistir()
        except KeyboardInterrupt:
            self.logger.info("Kullanici tarafindan durduruldu (Ctrl+C).")
            return 0
        except Exception as hata:
            self.logger.error("Pipeline beklenmeyen bir hatayla durdu: %s", hata)
            return 1
        finally:
            self.temizle()


def argumanlari_al() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROS + Kamera + YOLO Ates Tespit Pipeline")
    parser.add_argument(
        "--kaynak",
        choices=["ros", "opencv"],
        default="ros",
        help="Kamera goruntu kaynagi (varsayilan: ros)",
    )
    parser.add_argument(
        "--device",
        default="/dev/video0",
        help="Kamera cihaz yolu veya indeksi (varsayilan: /dev/video0)",
    )
    parser.add_argument(
        "--topic",
        default="/camera/image_raw",
        help="ROS kamera topic adi (varsayilan: /camera/image_raw)",
    )
    parser.add_argument(
        "--pixel-format",
        default="yuyv",
        help="usb_cam pixel formati: yuyv veya mjpeg (varsayilan: yuyv)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="best.pt dosya yolu (bos birakilirsa varsayilan yol kullanilir)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="YOLO guven esigi (varsayilan: 0.40)",
    )
    parser.add_argument(
        "--alev-onay-kare",
        type=int,
        default=3,
        help="ALEV_VAR icin alevin art arda gorulmesi gereken kare sayisi (varsayilan: 3)",
    )
    parser.add_argument(
        "--alev-birakma-kare",
        type=int,
        default=5,
        help="ALEV_YOK'a donmek icin art arda alevsiz kare sayisi (varsayilan: 5)",
    )
    parser.add_argument(
        "--kamera-timeout",
        type=float,
        default=3.5,
        help="ROS kamera akisi bekleme suresi (sn)",
    )
    parser.add_argument(
        "--goster",
        action="store_true",
        help="Ekranda canli goruntu penceresi acar",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Canli goruntuyu tarayicidan izlenecek sekilde yayinlar (Docker icin)",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=8080,
        help="Web yayini portu (varsayilan: 8080)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    pipeline = PipelineYoneticisi(argumanlari_al())
    sys.exit(pipeline.calistir())
