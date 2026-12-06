#!/usr/bin/env python3
"""Kamera ve anlık alev tespiti durum (state) yönetim modülü."""

import logging
import time
from enum import Enum
from typing import Optional

from log import logger_al


class KameraDurumu(Enum):
    """Kamera bağlantı ve akış durumları."""

    BEKLENIYOR = "KAMERA_BEKLENIYOR"
    CALISIYOR = "KAMERA_CALISIYOR"
    CALISMIYOR = "KAMERA_CALISMIYOR"


class AlevDurumu(Enum):
    """Anlık alev tespit durumları."""

    ALEV_YOK = "ALEV_YOK"
    ALEV_VAR = "ALEV_VAR"


class SistemDurumu:
    """Kamera ve alev durumlarını takip eder, hata durumunda sistemi korur."""

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        alev_log_araligi: float = 2.0,
        kamera_hata_log_araligi: float = 5.0,
        alev_onay_kare_sayisi: int = 3,
        alev_birakma_kare_sayisi: int = 5,
    ) -> None:
        self.logger = logger or logger_al("SistemDurumu")
        self.kamera_durumu: KameraDurumu = KameraDurumu.BEKLENIYOR
        self.alev_durumu: AlevDurumu = AlevDurumu.ALEV_YOK

        self.son_guven: float = 0.0
        self.son_kutu_sayisi: int = 0
        self.son_kare_zamani: float = 0.0

        self._alev_log_araligi = alev_log_araligi
        self._kamera_hata_log_araligi = kamera_hata_log_araligi
        self._son_alev_log_zamani: float = 0.0
        self._son_kamera_hata_log_zamani: float = 0.0

        # Yanlış alarm filtresi: ALEV_VAR için art arda N alevli kare,
        # ALEV_YOK'a dönüş için art arda M alevsiz kare gerekir.
        self._alev_onay_kare_sayisi = max(1, int(alev_onay_kare_sayisi))
        self._alev_birakma_kare_sayisi = max(1, int(alev_birakma_kare_sayisi))
        self._ardisik_alev_kare: int = 0
        self._ardisik_bos_kare: int = 0

    def kamera_guncelle(self, calisiyor: bool, mesaj: str = "") -> KameraDurumu:
        """
        Kamera durumunu günceller.

        Kamera çalışmıyorsa exception fırlatmadan loglar ve sistemin devamını sağlar.
        """
        simdi = time.monotonic()

        if calisiyor:
            self.son_kare_zamani = simdi
            if self.kamera_durumu != KameraDurumu.CALISIYOR:
                self.kamera_durumu = KameraDurumu.CALISIYOR
                detay = f" ({mesaj})" if mesaj else ""
                self.logger.info("KAMERA STATE -> %s%s", self.kamera_durumu.value, detay)
            return self.kamera_durumu

        onceki = self.kamera_durumu
        self.kamera_durumu = KameraDurumu.CALISMIYOR

        # Kamera çalışmıyorken alev durumu da güvenli olarak hemen sıfırlanır
        self.alev_sifirla("kamera goruntusu yok")

        if onceki != KameraDurumu.CALISMIYOR or (
            simdi - self._son_kamera_hata_log_zamani >= self._kamera_hata_log_araligi
        ):
            self._son_kamera_hata_log_zamani = simdi
            detay = f" | Sebep: {mesaj}" if mesaj else ""
            self.logger.error(
                "KAMERA STATE -> %s%s | Sistem guvenli modda beklemeye devam ediyor.",
                self.kamera_durumu.value,
                detay,
            )

        return self.kamera_durumu

    def alev_guncelle(
        self,
        alev_tespit: bool,
        guven: float = 0.0,
        kutu_sayisi: int = 0,
    ) -> AlevDurumu:
        """
        Kare bazlı tespit sonucuyla alev var/yok durumunu günceller.

        Yanlış alarmı önlemek için:
        - ALEV_VAR'a geçiş, alev art arda `alev_onay_kare_sayisi` karede görülünce,
        - ALEV_YOK'a dönüş, alev art arda `alev_birakma_kare_sayisi` karede görülmeyince yapılır.
        Alev doğrulandığında ve sürdükçe belirli aralıklarla loglanır.
        """
        simdi = time.monotonic()
        self.son_guven = guven if alev_tespit else 0.0
        self.son_kutu_sayisi = kutu_sayisi if alev_tespit else 0

        if alev_tespit:
            self._ardisik_alev_kare += 1
            self._ardisik_bos_kare = 0
        else:
            self._ardisik_bos_kare += 1
            self._ardisik_alev_kare = 0

        if self.alev_durumu == AlevDurumu.ALEV_YOK:
            if self._ardisik_alev_kare >= self._alev_onay_kare_sayisi:
                self.alev_durumu = AlevDurumu.ALEV_VAR
                self._son_alev_log_zamani = simdi
                self.logger.warning(
                    "ALEV STATE -> %s | Alev tespit edildi! (Art arda %d karede dogrulandi, "
                    "Kutu: %d, En Yuksek Guven: %%%.1f)",
                    self.alev_durumu.value,
                    self._ardisik_alev_kare,
                    kutu_sayisi,
                    guven * 100.0,
                )
            elif alev_tespit:
                self.logger.debug(
                    "Olasi alev, dogrulaniyor (%d/%d kare, Guven: %%%.1f)",
                    self._ardisik_alev_kare,
                    self._alev_onay_kare_sayisi,
                    guven * 100.0,
                )
            return self.alev_durumu

        # Durum ALEV_VAR
        if alev_tespit:
            if simdi - self._son_alev_log_zamani >= self._alev_log_araligi:
                self._son_alev_log_zamani = simdi
                self.logger.warning(
                    "ALEV STATE -> %s | Alev devam ediyor (Kutu: %d, En Yuksek Guven: %%%.1f)",
                    self.alev_durumu.value,
                    kutu_sayisi,
                    guven * 100.0,
                )
        elif self._ardisik_bos_kare >= self._alev_birakma_kare_sayisi:
            self.alev_durumu = AlevDurumu.ALEV_YOK
            self.logger.info(
                "ALEV STATE -> %s (Art arda %d karede alev gorulmedi)",
                self.alev_durumu.value,
                self._ardisik_bos_kare,
            )

        return self.alev_durumu

    def alev_sifirla(self, sebep: str = "") -> None:
        """Alev durumunu ve sayaçları beklemeden sıfırlar (örn. kamera koptuğunda)."""
        self._ardisik_alev_kare = 0
        self._ardisik_bos_kare = 0
        self.son_guven = 0.0
        self.son_kutu_sayisi = 0
        if self.alev_durumu != AlevDurumu.ALEV_YOK:
            self.alev_durumu = AlevDurumu.ALEV_YOK
            detay = f" ({sebep})" if sebep else ""
            self.logger.info("ALEV STATE -> %s sifirlandi%s", self.alev_durumu.value, detay)
