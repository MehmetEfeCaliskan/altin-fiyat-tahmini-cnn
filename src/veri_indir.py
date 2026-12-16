"""
1. ADIM: VERİ TOPLAMA
Yahoo Finance'ten günlük altın fiyatı ve altını etkileyen piyasa verilerini indirir.

Neden bu seriler?
  - GC=F      : Altın vadeli (ons/USD)            -> tahmin edilecek hedef
  - SI=F      : Gümüş                             -> altınla güçlü korelasyon
  - DX-Y.NYB  : Dolar endeksi (DXY)               -> dolar güçlenince altın genelde düşer
  - ^TNX      : ABD 10 yıllık tahvil faizi        -> faiz artınca altının "fırsat maliyeti" artar
  - CL=F      : Ham petrol                        -> enflasyon beklentisi göstergesi
  - ^GSPC     : S&P 500                           -> risk iştahı (güvenli liman etkisi)

Çalıştırma:  python src/veri_indir.py
Çıktı:       data/piyasa_verisi.csv
"""
from pathlib import Path

import pandas as pd
import yfinance as yf

SEMBOLLER = {
    "GC=F": "altin",
    "SI=F": "gumus",
    "DX-Y.NYB": "dolar_endeksi",
    "^TNX": "faiz_10y",
    "CL=F": "petrol",
    "^GSPC": "sp500",
}
BASLANGIC = "2005-01-01"
CIKTI = Path(__file__).resolve().parent.parent / "data" / "piyasa_verisi.csv"


def indir() -> pd.DataFrame:
    seriler = {}
    for sembol, ad in SEMBOLLER.items():
        df = yf.download(sembol, start=BASLANGIC, progress=False, auto_adjust=True)
        if df.empty:
            raise RuntimeError(f"{sembol} indirilemedi")
        seriler[ad] = df["Close"].squeeze()
        print(f"{ad:14s} {len(df):5d} gün  ({df.index.min().date()} -> {df.index.max().date()})")

    veri = pd.DataFrame(seriler)
    # Altının işlem gördüğü günleri esas al; diğer serilerdeki tatil boşluklarını
    # bir önceki günün değeriyle doldur (ileriye bakmadan -> veri sızıntısı yok).
    veri = veri[veri["altin"].notna()].ffill().dropna()
    # Vadeli kontrat verisindeki hatalı (sıfır/negatif) kayıtları temizle
    veri = veri[(veri > 0).all(axis=1)]
    veri.index.name = "tarih"
    return veri


if __name__ == "__main__":
    veri = indir()
    CIKTI.parent.mkdir(exist_ok=True)
    veri.to_csv(CIKTI, float_format="%.4f")
    print(f"\nKaydedildi: {CIKTI}  ({len(veri)} satır, {veri.shape[1]} sütun)")
