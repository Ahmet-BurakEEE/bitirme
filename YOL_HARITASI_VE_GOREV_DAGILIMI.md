# AGÜ BİTİRME PROJESİ: OTONOM YANGIN TESPİT VE MÜDAHALE ROBOTU
## Fiziksel Entegrasyon, Donanım ve Yazılım Uygulama Yol Haritası

---

## 1. PROJE ÖZETİ VE MEVCUT DURUM ANALİZİ

### 1.1. Tamamlanan Altyapı
- **Robot Platformu:** TurtleBot3 Burger şasesi, OpenCR 1.0 motor sürücüsü, NVIDIA Jetson Nano ve 360° LDS LiDAR fiziksel olarak birleştirildi.
- **Güç ve İletişim:** OpenCR dahili regülatöründen Jetson Nano'ya 5V besleme sağlandı, Wi-Fi üzerinden SSH ve ROS Master (`ROS_MASTER_URI`) köprüsü kuruldu, teleop ile ilk hareket doğrulandı.
- **Yazılım & Simülasyon:** Gazebo ortamında SLAM, AMCL ve A* navigasyon algoritmaları test edildi. Çoklu iş parçacıklı (multithreaded) IoT dinleyici ve YOLO durum makinesi (`yolo_yangin_iot.py`) simülasyonda doğrulandı.
- **Yapay Zekâ:** YOLOv8 yangın ve duman modeli 50 epoch eğitildi (3477 etiket, mAP@0.5 ≈ 0.63), kağıt yangınlarında tespit başarımı onaylandı.
- **IoT Sistemi:** ESP32 master-slave mimarisi, MQ-2 sensör okuması, 800 ppm logaritmik alarm eşiği ve canlı web paneli çalışır hale getirildi.

### 1.2. Kalan Hedefler
- Robot mekaniğinin sökülüp kaymaz ve dengeli biçimde yeniden toplanması.
- 3 odalı kapalı ahşap parkurun inşası ve IoT sensörlerinin duvara gömülmesi.
- Gerçek ortam SLAM haritasının çıkarılması ve oda koordinatlarının koda işlenmesi.
- Logitech USB web kamerasının entegrasyonu, YOLO modelinin baştan sona geliştirilmesi ve Jetson Nano üzerinde optimize edilmesi.
- 3D baskı arka su haznesi, dalgıç pompa ve röle devresi ile 5 saniye doğrulamalı yangın söndürme sisteminin kurulması.
- Uçtan uca senaryo testlerinin (A, B, C) gerçekleştirilmesi ($\ge 16/20$ başarı kriteri).

---

## 2. GÜNCELLENMİŞ EKİP GÖREV DAĞILIMI VE İŞ PAKETLERİ

```
                             [ PROJE KOORDİNASYONU ]
                                        │
         ┌──────────────────────────────┴──────────────────────────────┐
         ▼                                                             ▼
  AHMET BURAK BİLGİN                                            ERTUĞRUL UYSAL & MÜMİN MUTLUER
- Robot Mekanik Montajı & Bakımı                               - 3 Odalı Ahşap Parkur İnşası
- ROS Ağ, Sürücüler & Navigasyon                               - ESP32 + MQ-2 Montajı & Duvara Gömme
- Logitech Kamera Entegrasyonu                                 - Dayanıklı Kablolama (Ethernet/Pertinaks)
- YOLOv8 Model Eğitimi & Jetson Optimizasyonu                  - Web Paneli & HTTP JSON Durum Sunucusu
- Gerçek SLAM Haritası & Oda Koordinatları                     - IoT Alarm Doğrulama & Duman Testleri
- Otonom Karar Düğümü (yolo_yangin_iot.py)                     - 3D Arka Su Haznesi & Pompa/Röle Mekaniği
```

---

### 2.1. AHMET BURAK BİLGİN – Robot Mekaniği, ROS, YOLO Yapay Zekâ ve Karar Düğümü

#### İş Paketi A1: Robot Mekanik & Donanım Yenileme
1. **Robotu Tamamen Sökme ve Temizleme:**
   - Şaseyi, katmanları ve standoff vidalarını kontrol ederek söküp temizlemek.
2. **Kusursuz ve Kaymaz Montaj:**
   - **En Alt Kat:** Dynamixel motorlar ve OpenCR kartını sağlam vidalamak.
   - **Orta Kat:** Jetson Nano'yu standoff vidalarla boşluksuz sabitlemek; 3S LiPo bataryayı kaymayacak şekilde cırt cırt/kelepçe ile sabitlemek.
   - **En Üst Kat:** 360° LiDAR'ı robotun merkezine, yere tam paralel olarak vidalamak (eğim haritada bozulmaya yol açar).
3. **Kablo Yönetimi:**
   - LiDAR'ın sarkan mavi USB arayüz kartını şaseye çift taraflı bant veya cırt kelepçeyle sabitlemek.
   - Jetson Nano 5V güç ve USB veri kablolarını tekerleklere temas etmeyecek şekilde düzenlemek.
4. **Logitech Web Kamerası Montajı:**
   - Kamerayı robotun ön cephesine, LiDAR ışınlarını kesmeyecek yükseklikte ve yaklaşık 10°-15° yukarı bakacak şekilde sabitlemek.

#### İş Paketi A2: YOLO Modelinin Baştan Sona Geliştirilmesi ve Optimizasyonu
1. **Veri Setinin Genişletilmesi:**
   - Kapalı mekan, loş ışık, gölgeli alanlar ve farklı mesafelerden çekilmiş oda içi yangın/duman fotoğraflarını veri setine eklemek.
2. **Yeniden Model Eğitimi:**
   - Epoch sayısını 100-150 seviyesine çıkararak modeli yeniden eğitmek; Precision, Recall ve mAP değerlerini yükseltmek.
3. **Jetson Nano Üzerinde Optimizasyon:**
   - Eğitilen modeli Jetson Nano'da doğrudan PyTorch (`.pt`) veya yüksek FPS için **TensorRT (`.engine`)** formatına çevirerek test etmek.
4. **Kamera Düğümü Entegrasyonu:**
   - Jetson Nano üzerinde `usb_cam` paketini çalıştırarak Logitech kameranın `/camera/image_raw` başlığına kesintisiz görüntü basmasını sağlamak.

#### İş Paketi A3: Gerçek SLAM, Navigasyon ve Otonom Karar Düğümü
1. **Nihai SLAM Haritası:**
   - Ahşap ev kurulduktan sonra robotu teleop ile alanda gezdirerek `gmapping` ile temiz 2D harita çıkarmak ve kaydetmek (`map_saver`).
2. **Oda Koordinatlarının Çıkarılması:**
   - RViz üzerinde her odanın merkez ($X, Y$) koordinatlarını tespit edip koddaki `ROOMS` sözlüğüne girmek.
3. **Karar Kodunun Gerçek Sisteme Uyarlanması (`yolo_yangin_iot.py`):**
   - Gazebo HSV renk filtresini (`simulasyon_ates_tespiti`) devre dışı bırakmak; sadece gerçek YOLO çıkarımına (`tespit_yolo`) güvenmek.
   - ESP32'nin yeni IP'sini `ESP32_IP` satırına yazmak.
   - Hız parametrelerini (`max_vel_x: 0.35`, `SCAN_ANGULAR_SPEED: 0.40`, `APPROACH_LINEAR_SPEED: 0.25`) akıcı hale getirmek.
4. **Başlatıcı Betik (Startup Script):**
   - Tüm düğümleri tek komutla ayağa kaldıracak `startup.sh` dosyasını hazırlamak.

---

### 2.2. ERTUĞRUL UYSAL & MÜMİN MUTLUER – Ahşap Parkur, IoT Sistemi ve Yangın Müdahale Mekaniği

#### İş Paketi E-M1: 3 Odalı Ahşap Parkur İnşası
1. **Ölçü ve Tasarım:**
   - Robotun manevra yapabileceği genişlikte (kapı açıklıkları en az 45-50 cm) 3 odalı ve 1 koridorlu ahşap/MDF maket evi tasarlamak ve kurmak.
2. **Duvar Sabitleme:**
   - LiDAR lazer ışınlarının yansıma kayıplarını önlemek için duvarların dik ve sarsıntısız olmasını sağlamak.
3. **Kablo Kanalları:**
   - Sensör kablolarının robotun tekerleklerine dolanmaması için kabloları duvarların üst kenarlarından geçirmek.

#### İş Paketi E-M2: ESP32 ve MQ-2 Sensörlerinin Montajı & Kablolama
1. **Sensörlerin Duvara Montajı:**
   - Her odanın tavanına veya duvarın üst kısmına 1 adet MQ-2 gaz/duman sensörü monte etmek.
2. **Dayanıklı Kablolama (Breadboard İptali):**
   - Breadboard'u tamamen kaldırarak delikli pertinaks veya lehimli klemens bağlantısına geçmek.
   - Her odanın `5V`, `GND` ve `A0` hatlarını **CAT5/CAT6 Ethernet kablosu** damarlarıyla taşımak; ek yerlerini ısıyla büzüşen makaronla izole etmek.
   - Sensörlerin 150-200 mA akım ihtiyacını karşılamak için voltaj düşümünü multimetre ile kontrol etmek.

#### İş Paketi E-M3: Web Paneli, HTTP JSON API & IoT Testleri
1. **ESP32 Durum Sunucusu:**
   - ESP32'nin Wi-Fi üzerinden `/status` adresinde aşağıdaki JSON formatını kesintisiz yayınlamasını sağlamak:
     ```json
     {
       "alarm": true,
       "target_room": 2,
       "rooms": {
         "1": {"val": 210, "fire": false},
         "2": {"val": 850, "fire": true},
         "3": {"val": 180, "fire": false}
       }
     }
     ```
2. **Canlı Web Paneli:**
   - Odaların anlık gaz/duman değerlerini ve grafiklerini gösteren web panelini çalışır tutmak.
3. **IoT Duman Testleri:**
   - Gerçek duman/çakmak gazı vererek eşik değerinin (800 ppm) doğru tetiklendiğini ve JSON'da ilgili odanın `target_room` olarak yansıdığını test etmek.

#### İş Paketi E-M4: 3D Arka Su Haznesi, Pompa ve Röle Sistemi
1. **3D Arka Hazne Tasarımı ve Baskısı:**
   - Robotun arkasındaki sarhoş tekerlek (caster ball) üzerine oturacak ve OpenCR arka vida deliklerine sabitlenecek 3D su haznesi yuvasını basmak.
   - **Kritik Kural:** Hazne ve şişe yüksekliğinin LiDAR'ın 360° lazer tablasını kesinlikle kapatmamasını sağlamak.
2. **Pompa ve Nozul Montajı:**
   - 5V/12V mini dalgıç su pompasını 50-100 ml'lik hafif silindirik kaba yerleştirmek; silikon hortumu robotun önüne, kameranın hizasına uzatıp nozul takmak.
3. **Röle ve Güç Devresi:**
   - Pompanın Jetson Nano'yu yeniden başlatmasını (brownout) önlemek için pompayı doğrudan batarya/OpenCR güç hattından beslemek, tetiklemeyi 5V röle kartı üzerinden yapmak.

---

### 2.3. TÜM EKİP ORTAK ÇALIŞMALARI – Yangın Müdahale ve Uçtan Uca Doğrulama

1. **5 Saniye Doğrulama Kuralı:**
   - Robot hedeflenen odaya ulaştığında, kamera görüntüsünde ardışık 5 saniye boyunca %70 üzeri güven skoruyla yangın görülürse rölenin tetiklenmesi ve su püskürtülmesi.
2. **Uçtan Uca Senaryo Doğrulama Testleri (En Az 20 Tekrar):**
   - **Senaryo A (Yanlış Alarm Yok):** Normal hava şartlarında ve yanıltıcı kırmızı cisimlerde robotun beklemede kalması.
   - **Senaryo B (Sensörle Otonom Yönelim):** İlgili odaya duman verildiğinde robotun kapılardan geçerek doğru odaya ulaşması.
   - **Senaryo C (Doğrulama ve Müdahale):** Odaya varan robotun 360° tarama yaparak yangını bulması, yaklaşması ve suyu sıkarak alarm vermesi.
   - **Hedef:** $\ge 16/20$ test başarısı ile jüri video kanıtlarının oluşturulması.

---

## 3. ADIM ADIM UYGULAMA VE DOĞRULAMA KRONOLOJİSİ

```mermaid
flowchart TD
    A["1. Aşama: Robot Mekanik Yenileme & YOLO Eğitimi (Ahmet) / Ahşap Parkur (Ertuğrul + Mümin)"] --> B["2. Aşama: IoT Sensör Kablolama & Web Paneli (Ertuğrul + Mümin) / 3D Arka Hazne (Mümin)"]
    B --> C["3. Aşama: Ahşap Evde Gerçek SLAM & Oda Koordinatlarının Tespiti (Ahmet)"]
    C --> D["4. Aşama: yolo_yangin_iot.py Entegrasyonu & Röle Tetikleme"]
    D --> E["5. Aşama: Uçtan Uca Senaryo Testleri (A, B, C - En Az 20 Deneme)"]
```

| Aşama | Görev | Sorumlu | Çıktı / Doğrulama |
| :---: | :--- | :---: | :--- |
| **1** | Robotun sökülüp kaymaz montajı, kamera montajı | Ahmet | Rijit şase, teleop testi |
| **1** | YOLOv8 modelinin eğitilmesi ve Jetson testi | Ahmet | mAP artışı, canlı FPS kontrolü |
| **1** | 3 odalı ahşap parkurun dikilmesi | Ertuğrul & Mümin | Kapı genişlikleri $\ge 45\text{ cm}$ |
| **2** | Sensörlerin Ethernet kablosuyla duvara montajı | Ertuğrul & Mümin | Breadboard'suz kararlı 5V ölçümü |
| **2** | Web paneli ve `/status` JSON API doğrulaması | Ertuğrul & Mümin | Tarayıcıda JSON çıktısı |
| **2** | 3D arka su haznesi ve pompa montajı | Mümin | LiDAR görüş açısı engellenmemiş hazne |
| **3** | Gerçek ortam SLAM haritası çıkarılması | Ahmet | `my_house_map.yaml` ve `.pgm` |
| **3** | Oda koordinatlarının ($X, Y$) belirlenmesi | Ahmet | Koddaki `ROOMS` sözlüğü |
| **4** | Karar kodu entegrasyonu ve HSV iptali | Ahmet | Otonom hedef yönelimi |
| **4** | Pompa ve rölenin koda bağlanması | Ahmet & Mümin | Yangın teyidiyle su püskürtme |
| **5** | Senaryo A, B, C testleri (20 tekrar) | Tüm Ekip | $\ge 16/20$ test başarı raporu |
