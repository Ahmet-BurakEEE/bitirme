#!/usr/bin/env python3
# ============================================================
# TURTLEBOT3 + ROS NOETIC + CAMERA + YOLO + OPENCV + ESP32 IOT
# OTONOM YANGIN SONDURME ROBOTU PROJESI (V10 - IOT ENTEGRE - MEVCUT)
# ============================================================
# TESPIT STRATEJISI:
#   1. ESP32 IoT Sensor Grubu -> 4 odanin duman seviyesini Wi-Fi'dan dinler
#   2. Duman tespiti aninda robot ilgili odaya OTONOM olarak hareket eder
#   3. Odaya varildiginda 360 tarama baslar
#   4. YOLO modeli (birincil) + Simulasyon OpenCV (ikincil) yangini dogrular
#   5. Robot yangina guvenli mesafede yaklasip durur
# ============================================================

import sys
import threading
import numpy as np
import math
import time
import requests

sys.path.append('/opt/ros/noetic/lib/python3/dist-packages')

import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

print("1 - Kutuphaneler yuklendi")

# ============================================================
# 1. ESP32 IOT WI-FI AYARLARI
# ============================================================
ESP32_IP = "192.168.1.103"  # <-- Sadece IP adresi (basinda http olmadan)
ESP32_URL = f"http://{ESP32_IP}/status"

# ESP32 Veri Paylasim Degiskenleri (Thread-Safe)
esp32_lock = threading.Lock()
esp32_bagli = False
esp32_alarm_var = False
esp32_hedef_oda = None
esp32_oda_degerleri = {"1": {"val": 0, "fire": False},
                       "2": {"val": 0, "fire": False},
                       "3": {"val": 0, "fire": False},
                       "4": {"val": 0, "fire": False}}
esp32_thread_aktif = True

def esp32_dinleyici_thread():
    """
    Arka planda calisarak ESP32'nin /status JSON adresini dinler.
    Duman algilandiginda hedef odayi sisteme bildirir.
    """
    global esp32_bagli, esp32_alarm_var, esp32_hedef_oda, esp32_oda_degerleri
    print(f"[ESP32 THREAD] Baslatildi -> Dinlenen Adres: {ESP32_URL}")
    
    while esp32_thread_aktif and not rospy.is_shutdown():
        try:
            resp = requests.get(ESP32_URL, timeout=1.0)
            if resp.status_code == 200:
                veri = resp.json()
                with esp32_lock:
                    esp32_bagli = True
                    esp32_alarm_var = veri.get("alarm", False)
                    target = veri.get("target_room", 0)
                    esp32_hedef_oda = str(target) if target in [1, 2, 3, 4] else None
                    if "rooms" in veri:
                        esp32_oda_degerleri = veri["rooms"]
            else:
                with esp32_lock:
                    esp32_bagli = False
        except Exception:
            with esp32_lock:
                esp32_bagli = False
        
        time.sleep(0.4) # Saniyede ~2.5 kez sorgula

# ============================================================
# 2. MODEL YOLU VE AYARLAR
# ============================================================
MODEL_PATH = "/home/user/Desktop/Bitirme_Projesi/fire_smoke_v2_final/best.pt"

print("2 - YOLO modeli yukleniyor...")
model = YOLO(MODEL_PATH)
print("2 - YOLO modeli basariyla yuklendi")
print(f"   Model sinif isimleri: {model.names}")

# YOLO AYARLARI
CONF_ESIGI = 0.45
IOU_ESIGI = 0.45
IMG_BOYUTU = 640

# Ardisik kare onay sayisi (kucuk simule yanginlar icin 2 kare ideal)
ONAY_KARE_SAYISI = 2

# DEBUG modu - HSV maskesini ayri pencerede gosterir
DEBUG_MASKE = True

# Pencereler
PENCERE_KAMERA = "Kamera Goruntusu"
PENCERE_DURUM = "Sistem Durumu (ESP32 IoT)"
PENCERE_DEBUG = "DEBUG - HSV Maskesi"

bridge = CvBridge()
latest_frame = None
frame_lock = threading.Lock()

# Oda Merkez Koordinatlari
ROOMS = {
    '1': (2.60, 6.75),
    '2': (7.40, 6.75),
    '3': (2.60, 2.35),
    '4': (7.40, 2.35)
}

print("3 - Ayarlar ve Oda Koordinatlari tamamlandi")


# ============================================================
# 3. TESPIT FONKSIYONLARI
# ============================================================

def yangin_tespit_yolo(frame, result):
    """
    YOLO modeli ile yangin tespiti.
    Fiziki sistemde gercek yanginlari yakalamak icin.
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
            sinif_adi = model.names[cls]

            if sinif_adi.lower() == "fire":
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                width = x2 - x1
                height = y2 - y1
                area = width * height

                if conf > en_yuksek_guven:
                    en_yuksek_guven = conf
                    fire_center_x = (x1 + x2) / 2.0
                    fire_area = area
                    tespit_var = True

                renk = (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
                etiket = f"YOLO-YANGIN {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), renk, -1)
                cv2.putText(frame, etiket, (x1 + 3, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            elif sinif_adi.lower() == "smoke":
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                renk = (255, 150, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
                etiket = f"DUMAN {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), renk, -1)
                cv2.putText(frame, etiket, (x1 + 2, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return tespit_var, fire_center_x, fire_area


def simulasyon_ates_tespiti(frame):
    """
    GAZEBO SIMULASYONUNA OZEL yangin silindiri tespiti.
    """
    tespit_var = False
    fire_center_x = None
    fire_area = 0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- ARALIK 1: TURUNCU ALEV ---
    lower1 = np.array([5, 120, 100], dtype=np.uint8)
    upper1 = np.array([20, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)

    # --- ARALIK 2: SARI / ALTIN ALEV ---
    lower2 = np.array([20, 100, 150], dtype=np.uint8)
    upper2 = np.array([40, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower2, upper2)

    # --- ARALIK 3: KIRMIZI ALEV ---
    lower3 = np.array([0, 120, 80], dtype=np.uint8)
    upper3 = np.array([8, 255, 255], dtype=np.uint8)
    mask3 = cv2.inRange(hsv, lower3, upper3)

    # Tum maskeleri birlestir
    mask = mask1 | mask2 | mask3

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask_clean = cv2.dilate(mask_clean, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    if DEBUG_MASKE:
        debug_img = np.zeros_like(frame)
        debug_img[mask1 > 0] = (0, 128, 255)
        debug_img[mask2 > 0] = (0, 255, 255)
        debug_img[mask3 > 0] = (0, 0, 255)
        mask_bgr = cv2.cvtColor(mask_clean, cv2.COLOR_GRAY2BGR)
        debug_combined = np.hstack([debug_img, mask_bgr])
        cv2.imshow(PENCERE_DEBUG, debug_combined)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]

    en_iyi_kutu = None
    maks_alan = 0
    min_area = 30
    max_area = frame_area * 0.40

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area and area < max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / float(h) if h > 0 else 100.0

            if 0.10 < aspect_ratio < 6.0:
                if area > maks_alan:
                    maks_alan = area
                    en_iyi_kutu = (x, y, w, h, area)

    if en_iyi_kutu is not None:
        x, y, w, h, area = en_iyi_kutu
        fire_center_x = x + (w / 2.0)
        fire_area = w * h
        tespit_var = True

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        etiket = f"SIM-YANGIN ({int(area)}px)"
        (tw, th_), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x, max(0, y - th_ - 8)), (x + tw + 4, y), (0, 255, 0), -1)
        cv2.putText(frame, etiket, (x + 2, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    return tespit_var, fire_center_x, fire_area


def kamera_callback(msg):
    global latest_frame
    try:
        frame = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with frame_lock:
            latest_frame = frame
    except Exception:
        pass


def stop_robot(pub, move_base_client):
    pub.publish(Twist())
    if move_base_client is not None:
        move_base_client.cancel_all_goals()


# ============================================================
# 4. GELISTIRILMIS DURUM PENCERESI (ESP32 VERILERI DAHIL)
# ============================================================
def draw_status_window(state, target_room=None, room_coords=None,
                       onay_sayaci=0, onay_gerekli=ONAY_KARE_SAYISI,
                       tespit_kaynak="", esp_bagli=False, esp_odalar=None):
    img = np.zeros((620, 620, 3), dtype=np.uint8)
    y = 35

    def put_line(text, y_offset, font_scale=0.6, color=(255, 255, 255), thickness=1):
        cv2.putText(img, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        return y_offset + int(28 * font_scale * 1.5)

    y = put_line("========================================", y, 0.7)
    y = put_line("   OTONOM YANGIN ROBOTU + ESP32 IOT", y, 0.75, (0, 255, 255), 2)
    y = put_line("========================================", y, 0.7)
    y += 10

    # ESP32 Baglanti ve Canli Sensor Durumu
    baglanti_renk = (0, 255, 0) if esp_bagli else (0, 0, 255)
    baglanti_text = f"ESP32: BAGLI ({ESP32_IP})" if esp_bagli else f"ESP32: BEKLENIYOR ({ESP32_IP})"
    y = put_line(baglanti_text, y, 0.6, baglanti_renk, 2)
    y += 5

    if esp_odalar:
        for r_id in ['1', '2', '3', '4']:
            r_data = esp_odalar.get(r_id, {})
            val = r_data.get("val", 0)
            fire = r_data.get("fire", False)
            c = (0, 0, 255) if fire else (0, 255, 0)
            status_txt = "TEHLIKE!" if fire else "Normal"
            y = put_line(f"  [Oda {r_id} Gaz]: {val:>4} ppm  -> {status_txt}", y, 0.55, c, 1)

    y += 10
    y = put_line("----------------------------------------", y, 0.6, (120, 120, 120))

    if state == "IDLE":
        y = put_line("DURUM: BEKLEMEDE (OTONOM MOD)", y, 0.65, (0, 255, 255), 2)
        y += 10
        y = put_line("ESP32'den duman alarmı bekleniyor...", y, 0.6, (200, 200, 200))
        y = put_line("Duman algilandiginda robot odaya gider.", y, 0.55, (150, 150, 150))
        y += 15
        y = put_line("[Manuel Yedek]: Klavyeden 1, 2, 3, 4 basilabilir", y, 0.5, (100, 255, 100))
        y = put_line("[Q]: Acil Durdurma", y, 0.5, (0, 0, 255))

    elif state == "NAVIGATING_TO_ROOM":
        y = put_line("DURUM: ODAYA GIDILIYOR", y, 0.7, (255, 200, 0), 2)
        if target_room:
            y = put_line(f"Hedef: ODA {target_room} Merkezine Yonelindi", y, 0.65, (0, 255, 0), 2)
        y += 10
        y = put_line("Kamera ve YOLO odaya varinca acilacak.", y, 0.55, (200, 200, 200))

    elif state == "SCANNING":
        y = put_line("DURUM: 360 DERECE TARAMA YAPILIYOR", y, 0.7, (255, 200, 0), 2)
        y = put_line(f"Oda {target_room} ici taranarak yangin araniyor...", y, 0.55, (255, 255, 255))
        y += 10
        if onay_sayaci > 0:
            y = put_line(f"Yangin Adayi: {onay_sayaci}/{onay_gerekli} onay karesi", y, 0.6, (0, 165, 255), 2)

    elif state == "WAITING_AT_CENTER":
        y = put_line("DURUM: ODA MERKEZINDE BEKLEMEDE", y, 0.7, (0, 255, 255), 2)
        y = put_line("360 tarama bitti, bu odada yangin gorulmedi.", y, 0.55, (0, 255, 0))

    elif state in ["ORIENTING_TO_FIRE", "APPROACHING_FIRE"]:
        y = put_line("DURUM: YANGIN DOGRULANDI!", y, 0.75, (0, 0, 255), 2)
        if tespit_kaynak:
            y = put_line(f"Dogrulama: {tespit_kaynak}", y, 0.6, (0, 255, 255))
        y = put_line("Robot yangina guvenle yaklasiyor...", y, 0.6, (0, 165, 255))

    elif state == "STOP_AT_FIRE":
        y = put_line("DURUM: YANGINA ULASILDI - SONDURME", y, 0.75, (0, 255, 0), 2)
        y = put_line("Robot yanginin yaninda guvenle durdu.", y, 0.6, (0, 255, 0))

    elif state == "EMERGENCY_STOP":
        y = put_line("DURUM: ACIL DURDURMA TETIKLENDI!", y, 0.75, (0, 0, 255), 2)

    return img


# ============================================================
# 5. ANA ROS DUGUMU VE DONGU
# ============================================================
def main():
    global latest_frame, esp32_thread_aktif

    print("4 - ROS dugumu baslatiliyor...")
    try:
        rospy.init_node("yolo_yangin_iot", anonymous=True, disable_signals=True)
    except rospy.exceptions.ROSException:
        pass

    # ESP32 Dinleyici Thread'ini Baslat
    esp_thread = threading.Thread(target=esp32_dinleyici_thread, daemon=True)
    esp_thread.start()

    print("5 - ROS hazirliklari yapiliyor...")
    cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)

    move_base_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    print("    move_base sunucusu bekleniyor (Maksimum 10 saniye)...")
    navigasyon_aktif = move_base_client.wait_for_server(rospy.Duration(10.0))
    if not navigasyon_aktif:
        print("\n[DIKKAT] move_base bulunamadi! Robot otonom gidemeyecek.\n")
    else:
        print("    move_base sunucusuna basariyla baglanildi.")

    cv2.namedWindow(PENCERE_KAMERA, cv2.WINDOW_NORMAL)
    cv2.namedWindow(PENCERE_DURUM, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE_KAMERA, 640, 480)
    cv2.resizeWindow(PENCERE_DURUM, 620, 620)

    if DEBUG_MASKE:
        cv2.namedWindow(PENCERE_DEBUG, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(PENCERE_DEBUG, 1280, 480)

    rospy.Subscriber("/camera/image_raw", Image, kamera_callback, queue_size=1, buff_size=2**24)

    robot_state = "IDLE"
    target_room = None
    scan_start_time = None
    scan_completed = False

    SCAN_ANGULAR_SPEED = 0.25
    APPROACH_LINEAR_SPEED = 0.15

    ardisik_tespit_sayaci = 0
    son_fire_center_x = None
    son_fire_area = 0
    aktif_tespit_kaynak = ""
    ardisik_kayip_sayaci = 0
    KAYIP_TOLERANSI = 5

    # Alarm tetikleme kilidi (Ayni odada surekli tekrar tetiklemeyi engellemek icin)
    son_islenen_alarm_odasi = None

    print("\n========================================================")
    print("  OTONOM YANGIN ROBOTU + ESP32 IOT HAZIR!")
    print(f"  ESP32 Dinleniyor: {ESP32_URL}")
    print("  Klavye basma zorunlulugu kaldirildi!")
    print("  ESP32 duman gordugunde robot otonom olarak gidecektir.")
    print("========================================================\n")

    try:
        while not rospy.is_shutdown():
            current_frame = None
            with frame_lock:
                if latest_frame is not None:
                    current_frame = latest_frame.copy()
                    latest_frame = None

            ates_var = False
            fire_center_x = None
            fire_area = 0

            # ----------------------------------------------------
            # 1. ESP32'DEN OTONOM GOREV TETIKLEME (THREAD KONTROLU)
            # ----------------------------------------------------
            otomatik_oda = None
            suanki_alarm_var = False
            suanki_esp_bagli = False
            suanki_odalar = {}

            with esp32_lock:
                suanki_esp_bagli = esp32_bagli
                suanki_alarm_var = esp32_alarm_var
                suanki_odalar = esp32_oda_degerleri.copy()
                if esp32_alarm_var and esp32_hedef_oda in ['1', '2', '3', '4']:
                    otomatik_oda = esp32_hedef_oda

            # Eger alarm sonlandiysa kilidi ac
            if not suanki_alarm_var:
                son_islenen_alarm_odasi = None

            # Eger robot bosta (IDLE veya beklemede) ve yeni duman alarmi geldiyse:
            if otomatik_oda and (otomatik_oda != son_islenen_alarm_odasi) and \
               robot_state in ["IDLE", "WAITING_AT_CENTER", "STOP_AT_FIRE", "EMERGENCY_STOP"]:
                
                target_room = otomatik_oda
                son_islenen_alarm_odasi = otomatik_oda
                scan_completed = False
                ardisik_tespit_sayaci = 0
                ardisik_kayip_sayaci = 0
                aktif_tespit_kaynak = ""

                print(f"\n🚨 [ESP32 IOT ALARMI] ODA {target_room}'DE DUMAN TESPIT EDILDI!")
                print(f"🤖 Robot otonom olarak ODA {target_room} koordinatlarina ({ROOMS[target_room]}) hareket ediyor...\n")

                if navigasyon_aktif:
                    goal = MoveBaseGoal()
                    goal.target_pose.header.frame_id = "map"
                    goal.target_pose.header.stamp = rospy.Time.now()
                    goal.target_pose.pose.position.x = ROOMS[target_room][0]
                    goal.target_pose.pose.position.y = ROOMS[target_room][1]
                    goal.target_pose.pose.orientation.w = 1.0
                    move_base_client.send_goal(goal)

                robot_state = "NAVIGATING_TO_ROOM"

            # ----------------------------------------------------
            # 2. GORUNTU ISLEME VE YOLO (Sadece odadayken aktif)
            # ----------------------------------------------------
            yolo_aktif = (robot_state in ["SCANNING", "ORIENTING_TO_FIRE", "APPROACHING_FIRE", "WAITING_AT_CENTER"])

            if current_frame is not None:
                if yolo_aktif:
                    results = model.predict(
                        source=current_frame,
                        conf=CONF_ESIGI,
                        iou=IOU_ESIGI,
                        imgsz=IMG_BOYUTU,
                        verbose=False
                    )
                    tespit_yolo, yolo_cx, yolo_area = yangin_tespit_yolo(current_frame, results[0])

                    tespit_sim = False
                    sim_cx = None
                    sim_area = 0
                    if not tespit_yolo:
                        tespit_sim, sim_cx, sim_area = simulasyon_ates_tespiti(current_frame)

                    kare_tespit = False
                    tespit_kaynak = ""
                    if tespit_yolo:
                        kare_tespit = True
                        fire_center_x = yolo_cx
                        fire_area = yolo_area
                        tespit_kaynak = "YOLO Model"
                    elif tespit_sim:
                        kare_tespit = True
                        fire_center_x = sim_cx
                        fire_area = sim_area
                        tespit_kaynak = "Simulasyon OpenCV"

                    if kare_tespit:
                        ardisik_tespit_sayaci += 1
                        son_fire_center_x = fire_center_x
                        son_fire_area = fire_area
                        aktif_tespit_kaynak = tespit_kaynak
                        ardisik_kayip_sayaci = 0

                        if ardisik_tespit_sayaci >= ONAY_KARE_SAYISI:
                            ates_var = True
                            fire_center_x = son_fire_center_x
                            fire_area = son_fire_area
                    else:
                        ardisik_tespit_sayaci = 0
                        son_fire_center_x = None
                        son_fire_area = 0
                        if robot_state in ["ORIENTING_TO_FIRE", "APPROACHING_FIRE"]:
                            ardisik_kayip_sayaci += 1

                # ----------------------------------------------------
                # 3. DURUM MAKINESI (STATE MACHINE)
                # ----------------------------------------------------
                twist_msg = Twist()

                if robot_state == "NAVIGATING_TO_ROOM":
                    if navigasyon_aktif:
                        state = move_base_client.get_state()
                        if state == actionlib.GoalStatus.SUCCEEDED:
                            robot_state = "SCANNING"
                            scan_start_time = rospy.Time.now()
                            scan_completed = False
                            ardisik_tespit_sayaci = 0
                    else:
                        robot_state = "SCANNING"
                        scan_start_time = rospy.Time.now()
                        scan_completed = False
                        ardisik_tespit_sayaci = 0

                elif robot_state == "SCANNING":
                    if scan_completed:
                        stop_robot(cmd_vel_pub, move_base_client)
                        robot_state = "WAITING_AT_CENTER"
                    else:
                        if ates_var:
                            scan_completed = True
                            stop_robot(cmd_vel_pub, move_base_client)
                            robot_state = "ORIENTING_TO_FIRE"
                            ardisik_kayip_sayaci = 0
                            print(f"[!] YANGIN ONAYLANDI ({aktif_tespit_kaynak}) - Yangina yoneliniyor...")
                        else:
                            if ardisik_tespit_sayaci > 0:
                                twist_msg.angular.z = SCAN_ANGULAR_SPEED * 0.25
                            else:
                                twist_msg.angular.z = SCAN_ANGULAR_SPEED
                            cmd_vel_pub.publish(twist_msg)

                            donus_suresi = (2 * math.pi) / SCAN_ANGULAR_SPEED
                            elapsed = (rospy.Time.now() - scan_start_time).to_sec()

                            if elapsed >= donus_suresi:
                                stop_robot(cmd_vel_pub, move_base_client)
                                scan_completed = True
                                robot_state = "WAITING_AT_CENTER"

                elif robot_state == "WAITING_AT_CENTER":
                    stop_robot(cmd_vel_pub, None)

                elif robot_state == "ORIENTING_TO_FIRE":
                    if not ates_var:
                        if ardisik_kayip_sayaci >= KAYIP_TOLERANSI:
                            stop_robot(cmd_vel_pub, None)
                            print("[!] Yangin kayboldu, robot duruyor.")
                    else:
                        frame_center = current_frame.shape[1] / 2.0
                        error = frame_center - fire_center_x

                        if abs(error) < 30:
                            robot_state = "APPROACHING_FIRE"
                            ardisik_kayip_sayaci = 0
                        else:
                            twist_msg.angular.z = np.clip(error * 0.003, -0.4, 0.4)
                            cmd_vel_pub.publish(twist_msg)

                elif robot_state == "APPROACHING_FIRE":
                    if not ates_var:
                        if ardisik_kayip_sayaci >= KAYIP_TOLERANSI:
                            stop_robot(cmd_vel_pub, None)
                            print("[!] Yangin kayboldu, robot duruyor.")
                        else:
                            twist_msg.linear.x = APPROACH_LINEAR_SPEED * 0.5
                            cmd_vel_pub.publish(twist_msg)
                    else:
                        if fire_area > 12000:
                            stop_robot(cmd_vel_pub, None)
                            robot_state = "STOP_AT_FIRE"
                            print("[!] Yangina ulasildi, robot durdu.")
                        else:
                            frame_center = current_frame.shape[1] / 2.0
                            error = frame_center - fire_center_x
                            twist_msg.linear.x = APPROACH_LINEAR_SPEED
                            twist_msg.angular.z = np.clip(error * 0.002, -0.3, 0.3)
                            cmd_vel_pub.publish(twist_msg)

                elif robot_state == "STOP_AT_FIRE":
                    stop_robot(cmd_vel_pub, None)

                # PENCERELERI GOSTER
                cv2.imshow(PENCERE_KAMERA, current_frame)
                status_frame = draw_status_window(
                    robot_state, target_room, ROOMS.get(target_room),
                    ardisik_tespit_sayaci, ONAY_KARE_SAYISI, aktif_tespit_kaynak,
                    esp_bagli=suanki_esp_bagli, esp_odalar=suanki_odalar
                )
                cv2.imshow(PENCERE_DURUM, status_frame)

            # TUS KONTROLLERI (Sadece Acil Durdurma ve Opsiyonel Manuel Test)
            key = cv2.waitKey(10) & 0xFF

            if key == ord('q'):
                stop_robot(cmd_vel_pub, move_base_client)
                robot_state = "EMERGENCY_STOP"

            # Manuel test etmek isterseniz yine tuslar arka planda calisir
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')] and \
                    robot_state in ["IDLE", "WAITING_AT_CENTER", "STOP_AT_FIRE", "EMERGENCY_STOP"]:
                target_room = chr(key)
                scan_completed = False
                ardisik_tespit_sayaci = 0
                ardisik_kayip_sayaci = 0
                aktif_tespit_kaynak = ""

                if navigasyon_aktif:
                    goal = MoveBaseGoal()
                    goal.target_pose.header.frame_id = "map"
                    goal.target_pose.header.stamp = rospy.Time.now()
                    goal.target_pose.pose.position.x = ROOMS[target_room][0]
                    goal.target_pose.pose.position.y = ROOMS[target_room][1]
                    goal.target_pose.pose.orientation.w = 1.0
                    move_base_client.send_goal(goal)

                robot_state = "NAVIGATING_TO_ROOM"

    except KeyboardInterrupt:
        stop_robot(cmd_vel_pub, move_base_client)
    finally:
        esp32_thread_aktif = False
        stop_robot(cmd_vel_pub, move_base_client)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
