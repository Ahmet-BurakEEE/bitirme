#!/usr/bin/env python3
# ==============================================================================
# AGÜ BİTİRME PROJESİ: OTONOM YANGIN TESPİT VE MÜDAHALE ROBOTU
# TURTLEBOT3 + ROS NOETIC + JETSON NANO + YOLOv8 + ESP32 IOT + RÖLE/POMPA
# SÜRÜM: V11 - FİZİKSEL ENTEGRASYON VE DOĞRULAMA SÜRÜMÜ
# ==============================================================================
# YOL HARİTASI GEREKSİNİMLERİ:
#   1. ESP32 Master-Slave IoT dinleyici (3 Oda: 1, 2, 3)
#   2. Otonom move_base navigasyonu ile hedef odaya yönelim
#   3. Odaya varışta 360° tarama (SCAN_ANGULAR_SPEED = 0.40 rad/s)
#   4. Saf YOLOv8 çıkarımı (Gazebo HSV filtresi baypas edildi)
#   5. 5 Saniye Doğrulama Kuralı: >= %70 güven skoruyla kesintisiz 5 sn tespit
#   6. Jetson GPIO üzerinden 5V Röle ve Dalgıç Pompa ile su püskürtme
#   7. Yangın söndürme onayı ve güvenli bekleme/devriye durumuna geçiş
# ==============================================================================

import sys
import threading
import numpy as np
import math
import time
import requests

# ROS Noetic kütüphane yolu (Jetson Nano)
sys.path.append('/opt/ros/noetic/lib/python3/dist-packages')

import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

# ------------------------------------------------------------------------------
# JETSON GPIO / RÖLE DONANIM KONTROLÜ
# ------------------------------------------------------------------------------
RELE_PIN = 18  # Jetson Nano BOARD Pin 18 (veya BCM uyumlu pin)
POMPA_AKTIF_SURESI = 4.0  # Söndürme için su püskürtme süresi (saniye)

gpio_kullanilabilir = False
try:
    import Jetson.GPIO as GPIO
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(RELE_PIN, GPIO.OUT, initial=GPIO.LOW)
    gpio_kullanilabilir = True
    print(f"[DONANIM] Jetson.GPIO basariyla baslatildi. Role Pini: {RELE_PIN}")
except Exception as e:
    print(f"[UYARI] Jetson.GPIO yuklenemedi veya simule ortamda calisiyor: {e}")
    print("[BILGI] Role tetiklemeleri yazilimsal olarak loglanacaktir.")

def role_kontrol(aktif: bool):
    """
    Röleyi (dolayısıyla dalgıç pompayı) açar veya kapatır.
    Ters tetiklemeli röle kartları için mantık burada tersine çevrilebilir.
    """
    if gpio_kullanilabilir:
        # Standart 5V Röle kartı (HIGH = Açık, LOW = Kapalı)
        GPIO.output(RELE_PIN, GPIO.HIGH if aktif else GPIO.LOW)
    durum_str = "AÇIK (SU PÜSKÜRTÜLÜYOR)" if aktif else "KAPALI"
    print(f"[RÖLE/POMPA] Durum: {durum_str}")

# ==============================================================================
# 1. ESP32 IOT AYARLARI VE DİNLEYİCİ İŞ PARÇACIĞI (3 ODA)
# ==============================================================================
ESP32_IP = "192.168.1.103"  # ESP32'nin yerel ağdaki IP adresi
ESP32_URL = f"http://{ESP32_IP}/status"

esp32_lock = threading.Lock()
esp32_bagli = False
esp32_alarm_var = False
esp32_hedef_oda = None
esp32_oda_degerleri = {
    "1": {"val": 0, "fire": False},
    "2": {"val": 0, "fire": False},
    "3": {"val": 0, "fire": False}
}
esp32_thread_aktif = True

def esp32_dinleyici_thread():
    global esp32_bagli, esp32_alarm_var, esp32_hedef_oda, esp32_oda_degerleri
    print(f"[ESP32 THREAD] Baslatildi -> Dinlenen Adres: {ESP32_URL}")
    
    while esp32_thread_aktif and not rospy.is_shutdown():
        try:
            resp = requests.get(ESP32_URL, timeout=0.8)
            if resp.status_code == 200:
                veri = resp.json()
                with esp32_lock:
                    esp32_bagli = True
                    esp32_alarm_var = bool(veri.get("alarm", False))
                    target = veri.get("target_room", 0)
                    esp32_hedef_oda = str(target) if str(target) in ["1", "2", "3"] else None
                    if "rooms" in veri:
                        esp32_oda_degerleri = veri["rooms"]
            else:
                with esp32_lock:
                    esp32_bagli = False
        except Exception:
            with esp32_lock:
                esp32_bagli = False
        
        time.sleep(0.4)

# ==============================================================================
# 2. MODEL, KAMERA VE NAVİGASYON AYARLARI
# ==============================================================================
MODEL_PATH = "/home/user/Desktop/Bitirme_Projesi/fire_smoke_v2_final/best.pt"

print(f"[YOLO] Model yukleniyor: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print(f"[YOLO] Model basariyla yuklendi. Siniflar: {model.names}")

# YOLO Çıkarım Eşikleri
CONF_ESIGI = 0.40              # İlk tespit için alt eşik
DOGRULAMA_CONF_ESIGI = 0.70    # Yol Haritası 5 Saniye Doğrulama Kuralı (%70)
DOGRULAMA_SURESI = 5.0         # 5 Saniye kesintisiz doğrulama
IOU_ESIGI = 0.45
IMG_BOYUTU = 640

# Hız Parametreleri (Yol Haritası Bölüm 2.1 İş Paketi A3 ile güncellendi)
SCAN_ANGULAR_SPEED = 0.40      # 360° Oda İçi Tarama Açısal Hızı (rad/s)
APPROACH_LINEAR_SPEED = 0.25   # Yangına Yaklaşma Doğrusal Hızı (m/s)
APPROACH_ANGULAR_KP = 0.0025   # Merkezleme P-kontrolcü kazancı
YANGIN_DURMA_ALANI = 14000     # Güvenli müdahale mesafesi piksel alanı eşiği

# 3 Odalı Ahşap Ev Merkez Koordinatları (Gerçek SLAM sonrası güncellenecektir)
ROOMS = {
    '1': (2.50, 4.50),
    '2': (5.80, 4.50),
    '3': (4.10, 1.80)
}

# Görüntü Pencereleri
PENCERE_KAMERA = "Robot Kamera Görünümü (YOLOv8)"
PENCERE_DURUM = "Sistem Durum Paneli (AGÜ Fire Robot)"

bridge = CvBridge()
latest_frame = None
frame_lock = threading.Lock()

# ==============================================================================
# 3. GÖRÜNTÜ İŞLEME VE YANGIN TESPİT FONKSİYONU
# ==============================================================================
def yangin_tespit_yolo(frame, result):
    """
    YOLOv8 çıktısını işler. Yangın ve duman kutularını çizer.
    En yüksek güvene sahip yangın kutusunun merkezini ve alanını döndürür.
    """
    boxes = result.boxes
    tespit_var = False
    fire_center_x = None
    fire_area = 0
    en_yuksek_guven = 0.0

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            sinif_adi = model.names[cls].lower()

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            area = w * h

            if sinif_adi == "fire":
                if conf > en_yuksek_guven:
                    en_yuksek_guven = conf
                    fire_center_x = (x1 + x2) / 2.0
                    fire_area = area
                    tespit_var = True

                renk = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
                etiket = f"YANGIN %{int(conf*100)}"
                (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), renk, -1)
                cv2.putText(frame, etiket, (x1 + 3, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            elif sinif_adi == "smoke":
                renk = (255, 165, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
                etiket = f"DUMAN %{int(conf*100)}"
                (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), renk, -1)
                cv2.putText(frame, etiket, (x1 + 2, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return tespit_var, fire_center_x, fire_area, en_yuksek_guven

def kamera_callback(msg):
    global latest_frame
    try:
        frame = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with frame_lock:
            latest_frame = frame
    except Exception:
        pass

def stop_robot(pub, move_base_client=None):
    pub.publish(Twist())
    if move_base_client is not None:
        try:
            move_base_client.cancel_all_goals()
        except Exception:
            pass

# ==============================================================================
# 4. DURUM VE BİLGİ PANELİ ARAYÜZÜ
# ==============================================================================
def draw_status_window(state, target_room=None, dogrulama_suresi_kalan=0.0,
                       en_yuksek_conf=0.0, esp_bagli=False, esp_odalar=None,
                       pompa_aktif=False):
    img = np.zeros((640, 620, 3), dtype=np.uint8)
    y = 35

    def put_line(text, y_offset, font_scale=0.55, color=(255, 255, 255), thickness=1):
        cv2.putText(img, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        return y_offset + int(26 * font_scale * 1.6)

    y = put_line("========================================", y, 0.65)
    y = put_line("  AGÜ OTONOM YANGIN MÜDAHALE SİSTEMİ", y, 0.70, (0, 255, 255), 2)
    y = put_line("========================================", y, 0.65)
    y += 5

    # ESP32 ve 3 Oda Durumu
    baglanti_renk = (0, 255, 0) if esp_bagli else (0, 0, 255)
    baglanti_text = f"ESP32 IoT: BAGLI ({ESP32_IP})" if esp_bagli else f"ESP32 IoT: KOPUK ({ESP32_IP})"
    y = put_line(baglanti_text, y, 0.6, baglanti_renk, 2)

    if esp_odalar:
        for r_id in ['1', '2', '3']:
            r_data = esp_odalar.get(r_id, {})
            val = r_data.get("val", 0)
            fire = r_data.get("fire", False)
            c = (0, 0, 255) if fire else (0, 255, 0)
            durum_etiketi = "ALARM (DUMAN!)" if fire else "Normal"
            y = put_line(f"  [Oda {r_id} MQ-2]: {val:>4} ppm  -> {durum_etiketi}", y, 0.52, c, 1)

    y += 8
    y = put_line("----------------------------------------", y, 0.55, (100, 100, 100))

    # Pompa ve Röle Durumu
    pompa_renk = (0, 0, 255) if pompa_aktif else (150, 150, 150)
    pompa_text = "RÖLE / POMPA: AKTIF (SU SIKILIYOR!)" if pompa_aktif else "RÖLE / POMPA: BEKLEMEDE"
    y = put_line(pompa_text, y, 0.60, pompa_renk, 2)
    y += 5

    # Robot Durum Makinesi Gösterimi
    if state == "IDLE":
        y = put_line("DURUM: OTONOM BEKLEME MODU", y, 0.65, (0, 255, 255), 2)
        y = put_line("ESP32 duman alarmi (MQ-2 > 800 ppm) bekleniyor...", y, 0.52, (200, 200, 200))
        y += 10
        y = put_line("[Manuel Yedek]: Klavyeden 1, 2, 3 basilabilir", y, 0.48, (120, 255, 120))
        y = put_line("[Q]: Acil Durdurma", y, 0.48, (0, 0, 255))

    elif state == "NAVIGATING_TO_ROOM":
        y = put_line("DURUM: HEDEF ODAYA GIDILIYOR", y, 0.65, (255, 200, 0), 2)
        y = put_line(f"Hedef: ODA {target_room} Merkezine Yonelindi", y, 0.60, (0, 255, 0), 2)
        y = put_line("A* Navigasyon ve Engelden Kacma Aktif...", y, 0.50, (200, 200, 200))

    elif state == "SCANNING":
        y = put_line("DURUM: 360 DERECE YANGIN TARAMASI", y, 0.65, (255, 180, 0), 2)
        y = put_line(f"Oda {target_room} icinde yangin araniyor (0.40 rad/s)...", y, 0.52, (255, 255, 255))

    elif state == "ORIENTING_TO_FIRE":
        y = put_line("DURUM: YANGINA MERKEZLENİYOR", y, 0.65, (0, 165, 255), 2)
        y = put_line(f"YOLO Güven: %{int(en_yuksek_conf*100)}", y, 0.55, (0, 255, 255))

    elif state == "APPROACHING_FIRE":
        y = put_line("DURUM: YANGINA YAKLAŞILIYOR", y, 0.65, (0, 120, 255), 2)
        y = put_line(f"Güven: %{int(en_yuksek_conf*100)} - Yangına güvenli mesafe alınıyor", y, 0.52, (255, 255, 255))

    elif state == "VERIFYING_FIRE":
        y = put_line("DURUM: 5 SN DOĞRULAMA KURALI", y, 0.70, (0, 0, 255), 2)
        y = put_line(f"Güven: %{int(en_yuksek_conf*100)} (Gereken >= %70)", y, 0.58, (0, 255, 255), 2)
        y = put_line(f"Kalan Doğrulama Süresi: {dogrulama_suresi_kalan:.1f} sn", y, 0.65, (0, 255, 0), 2)

    elif state == "EXTINGUISHING_FIRE":
        y = put_line("DURUM: YANGIN SÖNDÜRÜLÜYOR!", y, 0.75, (0, 0, 255), 2)
        y = put_line("Pompa devrede! Su püskürtülüyor...", y, 0.60, (0, 255, 0), 2)

    elif state == "FIRE_EXTINGUISHED":
        y = put_line("DURUM: YANGIN BAŞARIYLA SÖNDÜRÜLDÜ", y, 0.70, (0, 255, 0), 2)
        y = put_line("Sistem güvenli bekleme moduna geçti.", y, 0.55, (200, 255, 200))

    elif state == "WAITING_AT_CENTER":
        y = put_line("DURUM: ODA TEMİZ - YANGIN YOK", y, 0.65, (0, 255, 255), 2)
        y = put_line("360 tarama tamamlandi, yangin tespit edilmedi.", y, 0.52, (200, 255, 200))

    elif state == "EMERGENCY_STOP":
        y = put_line("DURUM: ACİL DURDURMA TETİKLENDİ", y, 0.75, (0, 0, 255), 2)

    return img

# ==============================================================================
# 5. ANA ROS DÜĞÜMÜ VE KONTROL DÖNGÜSÜ
# ==============================================================================
def main():
    global latest_frame, esp32_thread_aktif

    print("[BAŞLATILIYOR] ROS Düğümü: yolo_yangin_iot_v11")
    try:
        rospy.init_node("yolo_yangin_iot_v11", anonymous=True, disable_signals=True)
    except rospy.exceptions.ROSException:
        pass

    # ESP32 Dinleyici Thread'ini Başlat
    esp_thread = threading.Thread(target=esp32_dinleyici_thread, daemon=True)
    esp_thread.start()

    cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)

    move_base_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    print("[NAVİGASYON] move_base sunucusu bekleniyor...")
    navigasyon_aktif = move_base_client.wait_for_server(rospy.Duration(8.0))
    if not navigasyon_aktif:
        print("[UYARI] move_base sunucusu bulunamadi! Robot simule/manuel test modunda.")
    else:
        print("[NAVİGASYON] move_base sunucusuna basariyla baglanildi.")

    # Arayüz Pencereleri
    cv2.namedWindow(PENCERE_KAMERA, cv2.WINDOW_NORMAL)
    cv2.namedWindow(PENCERE_DURUM, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE_KAMERA, 640, 480)
    cv2.resizeWindow(PENCERE_DURUM, 620, 640)

    # Kamera Abonesi
    rospy.Subscriber("/camera/image_raw", Image, kamera_callback, queue_size=1, buff_size=2**24)

    # Durum Makinesi Değişkenleri
    robot_state = "IDLE"
    target_room = None
    scan_start_time = None
    scan_completed = False

    verification_start_time = None
    extinguish_start_time = None
    pompa_calisiyor = False

    ardisik_kayip_sayaci = 0
    KAYIP_TOLERANSI = 6
    son_islenen_alarm_odasi = None

    print("\n========================================================")
    print("  AGÜ OTONOM YANGIN ROBOTU (V11) HAZIR")
    print(f"  ESP32 Dinlenen Adres: {ESP32_URL}")
    print("  Oda Sayısı: 3 | 5 Sn Kuralı Eşiği: %70 Güven")
    print("========================================================\n")

    try:
        while not rospy.is_shutdown():
            current_frame = None
            with frame_lock:
                if latest_frame is not None:
                    current_frame = latest_frame.copy()
                    latest_frame = None

            # ------------------------------------------------------------------
            # 1. ESP32 ALARM VE HEDEF KONTROLÜ
            # ------------------------------------------------------------------
            otomatik_oda = None
            with esp32_lock:
                suanki_esp_bagli = esp32_bagli
                suanki_alarm_var = esp32_alarm_var
                suanki_odalar = esp32_oda_degerleri.copy()
                if esp32_alarm_var and esp32_hedef_oda in ['1', '2', '3']:
                    otomatik_oda = esp32_hedef_oda

            if not suanki_alarm_var:
                son_islenen_alarm_odasi = None

            # Yeni alarm geldiğinde otonom görevi başlat
            if otomatik_oda and (otomatik_oda != son_islenen_alarm_odasi) and \
               robot_state in ["IDLE", "WAITING_AT_CENTER", "FIRE_EXTINGUISHED", "EMERGENCY_STOP"]:
                
                target_room = otomatik_oda
                son_islenen_alarm_odasi = otomatik_oda
                scan_completed = False
                ardisik_kayip_sayaci = 0

                print(f"\n🚨 [ESP32 IOT ALARMI] ODA {target_room}'DE DUMAN TESPİT EDİLDİ!")
                print(f"🤖 Robot ODA {target_room} koordinatına yöneliyor: {ROOMS.get(target_room)}\n")

                if navigasyon_aktif and target_room in ROOMS:
                    goal = MoveBaseGoal()
                    goal.target_pose.header.frame_id = "map"
                    goal.target_pose.header.stamp = rospy.Time.now()
                    goal.target_pose.pose.position.x = ROOMS[target_room][0]
                    goal.target_pose.pose.position.y = ROOMS[target_room][1]
                    goal.target_pose.pose.orientation.w = 1.0
                    move_base_client.send_goal(goal)

                robot_state = "NAVIGATING_TO_ROOM"

            # ------------------------------------------------------------------
            # 2. YOLOv8 MODEL ÇIKARIMI (Saf YOLO - HSV İptal)
            # ------------------------------------------------------------------
            tespit_var = False
            fire_cx = None
            fire_area = 0
            en_yuksek_conf = 0.0

            yolo_aktif = (robot_state in [
                "SCANNING", "ORIENTING_TO_FIRE", "APPROACHING_FIRE",
                "VERIFYING_FIRE", "EXTINGUISHING_FIRE"
            ])

            if current_frame is not None and yolo_aktif:
                results = model.predict(
                    source=current_frame,
                    conf=CONF_ESIGI,
                    iou=IOU_ESIGI,
                    imgsz=IMG_BOYUTU,
                    verbose=False
                )
                tespit_var, fire_cx, fire_area, en_yuksek_conf = yangin_tespit_yolo(current_frame, results[0])

                if not tespit_var and robot_state in ["ORIENTING_TO_FIRE", "APPROACHING_FIRE"]:
                    ardisik_kayip_sayaci += 1
                else:
                    ardisik_kayip_sayaci = 0

            # ------------------------------------------------------------------
            # 3. DURUM MAKİNESİ (STATE MACHINE)
            # ------------------------------------------------------------------
            twist_msg = Twist()
            dogrulama_kalan_sure = 0.0

            if robot_state == "NAVIGATING_TO_ROOM":
                if navigasyon_aktif:
                    state = move_base_client.get_state()
                    if state == actionlib.GoalStatus.SUCCEEDED:
                        print(f"[NAVİGASYON] Oda {target_room} merkezine varildi. 360° tarama basliyor.")
                        robot_state = "SCANNING"
                        scan_start_time = rospy.Time.now()
                        scan_completed = False
                else:
                    # Simülasyon/Test bypass
                    time.sleep(1.0)
                    robot_state = "SCANNING"
                    scan_start_time = rospy.Time.now()

            elif robot_state == "SCANNING":
                if tespit_var and en_yuksek_conf >= CONF_ESIGI:
                    stop_robot(cmd_vel_pub, move_base_client)
                    scan_completed = True
                    robot_state = "ORIENTING_TO_FIRE"
                    print(f"[!] YANGIN GÖRÜLDÜ (%{int(en_yuksek_conf*100)}) - Merkezleniyor...")
                else:
                    twist_msg.angular.z = SCAN_ANGULAR_SPEED
                    cmd_vel_pub.publish(twist_msg)

                    donus_suresi = (2.0 * math.pi) / SCAN_ANGULAR_SPEED
                    elapsed = (rospy.Time.now() - scan_start_time).to_sec()

                    if elapsed >= donus_suresi:
                        stop_robot(cmd_vel_pub, move_base_client)
                        scan_completed = True
                        robot_state = "WAITING_AT_CENTER"
                        print("[BİLGİ] 360° tarama bitti. Yangın tespit edilemedi.")

            elif robot_state == "ORIENTING_TO_FIRE":
                if not tespit_var:
                    if ardisik_kayip_sayaci >= KAYIP_TOLERANSI:
                        stop_robot(cmd_vel_pub)
                        robot_state = "SCANNING"
                        scan_start_time = rospy.Time.now()
                else:
                    frame_w = current_frame.shape[1]
                    error = (frame_w / 2.0) - fire_cx

                    if abs(error) < 25:
                        stop_robot(cmd_vel_pub)
                        robot_state = "APPROACHING_FIRE"
                    else:
                        twist_msg.angular.z = np.clip(error * 0.0035, -0.4, 0.4)
                        cmd_vel_pub.publish(twist_msg)

            elif robot_state == "APPROACHING_FIRE":
                if not tespit_var:
                    if ardisik_kayip_sayaci >= KAYIP_TOLERANSI:
                        stop_robot(cmd_vel_pub)
                        robot_state = "SCANNING"
                        scan_start_time = rospy.Time.now()
                else:
                    if fire_area >= YANGIN_DURMA_ALANI:
                        stop_robot(cmd_vel_pub)
                        robot_state = "VERIFYING_FIRE"
                        verification_start_time = rospy.Time.now()
                        print("[!] GÜVENLİ MESAFEYE ULAŞILDI. 5 Saniye Doğrulama Kuralı Başlıyor...")
                    else:
                        frame_w = current_frame.shape[1]
                        error = (frame_w / 2.0) - fire_cx
                        twist_msg.linear.x = APPROACH_LINEAR_SPEED
                        twist_msg.angular.z = np.clip(error * APPROACH_ANGULAR_KP, -0.3, 0.3)
                        cmd_vel_pub.publish(twist_msg)

            # ------------------------------------------------------------------
            # 5 SANİYE DOĞRULAMA KURALI (Bölüm 2.3 - Yol Haritası)
            # ------------------------------------------------------------------
            elif robot_state == "VERIFYING_FIRE":
                stop_robot(cmd_vel_pub)
                
                # Yangın hala görünüyor mu ve güven skoru >= %70 mi?
                if tespit_var and en_yuksek_conf >= DOGRULAMA_CONF_ESIGI:
                    gecen_sure = (rospy.Time.now() - verification_start_time).to_sec()
                    dogrulama_kalan_sure = max(0.0, DOGRULAMA_SURESI - gecen_sure)

                    if gecen_sure >= DOGRULAMA_SURESI:
                        print(f"🔥 [ONAYLANDI] 5 Saniye boyunca %{int(en_yuksek_conf*100)} guvenle yangin teyit edildi!")
                        robot_state = "EXTINGUISHING_FIRE"
                        extinguish_start_time = rospy.Time.now()
                        pompa_calisiyor = True
                        role_kontrol(True)
                else:
                    # %70 altına düşerse veya yangın kaybolursa doğrulama sayacını sıfırla
                    verification_start_time = rospy.Time.now()

            # ------------------------------------------------------------------
            # YANGIN SÖNDÜRME (RÖLE VE POMPA TETİKLEME)
            # ------------------------------------------------------------------
            elif robot_state == "EXTINGUISHING_FIRE":
                stop_robot(cmd_vel_pub)
                gecen_pompa_suresi = (rospy.Time.now() - extinguish_start_time).to_sec()

                if gecen_pompa_suresi >= POMPA_AKTIF_SURESI:
                    pompa_calisiyor = False
                    role_kontrol(False)
                    robot_state = "FIRE_EXTINGUISHED"
                    print("✅ [MÜDAHALE TAMAMLANDI] Yangın söndürüldü, pompa kapatıldı.")

            elif robot_state in ["WAITING_AT_CENTER", "FIRE_EXTINGUISHED"]:
                stop_robot(cmd_vel_pub)

            # ------------------------------------------------------------------
            # PENCERELERİ GÜNCELLE VE GÖSTER
            # ------------------------------------------------------------------
            if current_frame is not None:
                cv2.imshow(PENCERE_KAMERA, current_frame)

            durum_img = draw_status_window(
                state=robot_state,
                target_room=target_room,
                dogrulama_suresi_kalan=dogrulama_kalan_sure,
                en_yuksek_conf=en_yuksek_conf,
                esp_bagli=suanki_esp_bagli,
                esp_odalar=suanki_odalar,
                pompa_aktif=pompa_calisiyor
            )
            cv2.imshow(PENCERE_DURUM, durum_img)

            # ------------------------------------------------------------------
            # TUŞ VE ACİL DURDURMA KONTROLLERİ
            # ------------------------------------------------------------------
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q'):
                stop_robot(cmd_vel_pub, move_base_client)
                pompa_calisiyor = False
                role_kontrol(False)
                robot_state = "EMERGENCY_STOP"
                print("[!] ACİL DURDURMA TETİKLENDİ!")

            elif key in [ord('1'), ord('2'), ord('3')] and \
                 robot_state in ["IDLE", "WAITING_AT_CENTER", "FIRE_EXTINGUISHED", "EMERGENCY_STOP"]:
                target_room = chr(key)
                scan_completed = False
                ardisik_kayip_sayaci = 0
                print(f"[MANUEL TEST] ODA {target_room} seçildi.")

                if navigasyon_aktif and target_room in ROOMS:
                    goal = MoveBaseGoal()
                    goal.target_pose.header.frame_id = "map"
                    goal.target_pose.header.stamp = rospy.Time.now()
                    goal.target_pose.pose.position.x = ROOMS[target_room][0]
                    goal.target_pose.pose.position.y = ROOMS[target_room][1]
                    goal.target_pose.pose.orientation.w = 1.0
                    move_base_client.send_goal(goal)

                robot_state = "NAVIGATING_TO_ROOM"

    except KeyboardInterrupt:
        pass
    finally:
        esp32_thread_aktif = False
        role_kontrol(False)
        stop_robot(cmd_vel_pub, move_base_client)
        cv2.destroyAllWindows()
        if gpio_kullanilabilir:
            try:
                GPIO.cleanup()
            except Exception:
                pass
        print("[SİSTEM] Düğüm sonlandırıldı ve kaynaklar temizlendi.")

if __name__ == "__main__":
    main()
