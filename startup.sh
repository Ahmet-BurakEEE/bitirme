#!/usr/bin/env bash
# ==============================================================================
# AGÜ BİTİRME PROJESİ: OTONOM YANGIN TESPİT VE MÜDAHALE ROBOTU
# TEK TUŞLA TÜM SİSTEMİ BAŞLATMA BETİĞİ (STARTUP SCRIPT)
# ==============================================================================

set -e

# Renkli çıktı tanımları
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}================================================================${NC}"
echo -e "${BLUE}   AGÜ OTONOM YANGIN SÖNDÜRME ROBOTU - SİSTEM BAŞLATICI        ${NC}"
echo -e "${BLUE}================================================================${NC}"

# 1. Ortam Değişkenleri ve ROS Kurulumu
export TURTLEBOT3_MODEL=burger
source /opt/ros/noetic/setup.bash

# Çalışma dizini kontrolü (Kendi catkin_ws yolunuz ile güncelleyebilirsiniz)
if [ -f "$HOME/catkin_ws/devel/setup.bash" ]; then
    source "$HOME/catkin_ws/devel/setup.bash"
fi

MAP_PATH="${1:-$HOME/catkin_ws/src/turtlebot3_fire_robot/maps/my_house_map.yaml}"
MODEL_WEIGHTS="/home/user/Desktop/Bitirme_Projesi/fire_smoke_v2_final/best.pt"

echo -e "${GREEN}[1/5] ROS Ortamı ve TurtleBot3 Burger parametreleri yüklendi.${NC}"
echo -e "${GREEN}      Kullanılan Harita: ${MAP_PATH}${NC}"

# 2. USB Yetkilendirmeleri (OpenCR, LiDAR, Logitech Kamera)
echo -e "${YELLOW}[2/5] USB ve Donanım Aygıt İzinleri Kontrol Ediliyor...${NC}"
sudo chmod 666 /dev/ttyACM* /dev/ttyUSB* /dev/video* 2>/dev/null || true

# 3. Arka Planda Çalışacak Oturumları Temizle
echo -e "${YELLOW}[3/5] Eski oturumlar sonlandırılıyor...${NC}"
killall -9 roscore rosmaster python3 2>/dev/null || true
sleep 1

# 4. Başlatma Fonksiyonu (Yeni terminal sekmeleri veya arka plan processleri)
echo -e "${GREEN}[4/5] Düğümler Başlatılıyor...${NC}"

# A) ROS Core
roscore &
PID_CORE=$!
sleep 2

# B) TurtleBot3 Bringup (OpenCR + LDS-01 LiDAR)
echo -e "${BLUE}   -> TurtleBot3 Donanım Sürücüleri Başlatılıyor...${NC}"
roslaunch turtlebot3_bringup turtlebot3_robot.launch &
PID_BRINGUP=$!
sleep 3

# C) Logitech USB Kamera (/camera/image_raw)
echo -e "${BLUE}   -> Logitech USB Web Kamera Düğümü Başlatılıyor...${NC}"
rosrun usb_cam usb_cam_node _video_device:="/dev/video0" _image_width:=640 _image_height:=480 _pixel_format:=yuyv &
PID_CAM=$!
sleep 2

# D) Navigasyon ve AMCL (move_base)
if [ -f "$MAP_PATH" ]; then
    echo -e "${BLUE}   -> AMCL ve move_base Harita ile Başlatılıyor...${NC}"
    roslaunch turtlebot3_navigation turtlebot3_navigation.launch map_file:="$MAP_PATH" open_rviz:=false &
    PID_NAV=$!
    sleep 4
else
    echo -e "${RED}[UYARI] Harita dosyası bulunamadı (${MAP_PATH}). move_base başlatılamadı!${NC}"
fi

# 5. Ana Karar Düğümü (YOLOv8 + ESP32 IoT + Röle)
echo -e "${GREEN}[5/5] Otonom Karar Düğümü Çalıştırılıyor...${NC}"
echo -e "${YELLOW}----------------------------------------------------------------${NC}"
echo -e "${YELLOW}Durdurmak için Ctrl+C tuşlarına basınız.${NC}"
echo -e "${YELLOW}----------------------------------------------------------------${NC}"

python3 yolo_yangin_iot_v11.py

# Kapanış Temizliği
echo -e "${RED}Sistem kapatılıyor, arka plan servisleri durduruluyor...${NC}"
kill -9 $PID_CAM $PID_NAV $PID_BRINGUP $PID_CORE 2>/dev/null || true
echo -e "${GREEN}Tüm düğümler güvenle durduruldu.${NC}"
