"""
1b. ADIM: MAKROEKONOMİK VERİ TOPLAMA (hocanın önerisi: Fed faizi, borsalar vb.)

Yahoo Finance:
  - ^IRX      : ABD 3 aylık hazine bonosu faizi -> Fed beklentilerini günlük yansıtır
  - ^VIX      : Korku endeksi                    -> panikte altına kaçış ("güvenli liman")
  - ^GDAXI    : Almanya DAX                      -> Avrupa risk iştahı
  - ^N225     : Japonya Nikkei 225               -> Asya risk iştahı
  - XU100.IS  : Borsa İstanbul 100               -> yerel piyasa

FRED (ABD Merkez Bankası St. Louis şubesi veritabanı, ücretsiz, anahtar gerekmez):
  - DFEDTAR / DFEDTARU : Fed politika faizi hedefi (2008'e kadar tek değer, sonra üst sınır)
  - DFII10             : 10 yıllık REEL faiz (enflasyona endeksli tahvil, TIPS)
                         -> literatürde altının en güçlü belirleyicisi: reel faiz düşünce
                            faiz getirmeyen altını tutmanın maliyeti azalır
  - T10YIE             : 10 yıllık enflasyon beklentisi (başabaş oranı)

Veri sızıntısına karşı: FRED serileri bir gün sonra yayımlandığı için
1 işlem günü geciktirilir (t gününde ancak t-1'in değeri bilinir).

Çalıştırma:  python src/makro_indir.py     (önce veri_indir.py çalışmış olmalı)
Çıktı:       data/makro_verisi.csv  (altının işlem günlerine hizalı)
"""
import io
import time
import urllib.request
from pathlib import Path

import pandas as pd

from veri_indir import yahoo_indir

KOK = Path(__file__).resolve().parent.parent
PIYASA = KOK / "data" / "piyasa_verisi.csv"
CIKTI = KOK / "data" / "makro_verisi.csv"
BASLANGIC = "2004-06-01"   # 60 günlük değişimler için biraz erken başla

YAHOO = {
    "^IRX": "faiz_3ay",
    "^VIX": "vix",
    "^GDAXI": "dax",
    "^N225": "nikkei",
    "XU100.IS": "bist100",
}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def fred(seri_id: str, deneme: int = 3) -> pd.Series:
    for i in range(deneme):
        try:
            with urllib.request.urlopen(FRED_URL.format(seri_id), timeout=60) as yanit:
                df = pd.read_csv(io.BytesIO(yanit.read()), index_col=0, parse_dates=True, na_values=".")
            break
        except Exception as e:  # noqa: BLE001
            if i == deneme - 1:
                raise RuntimeError(f"FRED'den {seri_id} indirilemedi ({e})") from e
            time.sleep(2 * (i + 1))
    return df.iloc[:, 0].astype(float).dropna()


def indir(altin_gunleri: pd.DatetimeIndex) -> pd.DataFrame:
    seriler = {}
    for sembol, ad in YAHOO.items():
        df = yahoo_indir(sembol, BASLANGIC)
        seriler[ad] = df["Close"].squeeze()
        print(f"{ad:20s} {len(df):5d} gün  (Yahoo {sembol})")

    fed_eski, fed_yeni = fred("DFEDTAR"), fred("DFEDTARU")
    fred_seriler = {
        "fed_faizi": pd.concat([fed_eski[fed_eski.index < fed_yeni.index.min()], fed_yeni]),
        "reel_faiz_10y": fred("DFII10"),
        "enflasyon_beklentisi": fred("T10YIE"),
    }
    for ad, s in fred_seriler.items():
        print(f"{ad:20s} {len(s):5d} gün  (FRED)")

    # Tüm tarihlerin birleşimi üzerinde ileri doldur, sonra altının günlerini seç:
    # böylece t günü için yalnızca t ve öncesinde bilinen son değer kullanılır.
    def hizala(sozluk):
        df = pd.DataFrame(sozluk)
        tum = df.index.union(altin_gunleri)
        return df.reindex(tum).ffill().reindex(altin_gunleri)

    yahoo = hizala(seriler)
    fredh = hizala(fred_seriler).shift(1)        # yayın gecikmesi: 1 işlem günü
    makro = pd.concat([yahoo, fredh], axis=1)
    makro.index.name = "tarih"
    return makro


if __name__ == "__main__":
    gunler = pd.read_csv(PIYASA, index_col=0, parse_dates=True).index
    makro = indir(gunler)
    eksik = makro.isna().sum()
    makro.to_csv(CIKTI, float_format="%.4f")
    print(f"\nKaydedildi: {CIKTI}  ({len(makro)} satır, {makro.shape[1]} sütun)")
    print("Eksik değer (seri başındaki):", eksik[eksik > 0].to_dict() or "yok")
