"""
6. ADIM: GERÇEK TAHMİN (sunum/demo için)

En güncel veriyi indirir, eğitilmiş CNN topluluğunu yükler ve
1, 3, 7, 10 işlem günü sonrası için altın fiyatı tahmini üretir.

Çalıştırma:  python src/tahmin_et.py            (güncel veriyi indirir)
             python src/tahmin_et.py --yerel    (data/piyasa_verisi.csv'yi kullanır)
             python src/tahmin_et.py --model TCN
             python src/tahmin_et.py --set makro   (makro verili modellerle)

Aynı tahmin, tarayıcı arayüzünde de gösterilir: app.py (streamlit run app.py)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from egit import OZ_SETLERI, klasorler
from modeller import model_olustur
from ozellikler import UFUKLAR, veri_setlerini_hazirla

KOK = Path(__file__).resolve().parent.parent


def veri_getir(oz_seti: str = "temel", yerel: bool = False):
    """Piyasa (ve gerekirse makro) verisini döndürür: canlı indirme veya depodaki CSV."""
    makro = None
    if yerel:
        veri = pd.read_csv(KOK / "data" / "piyasa_verisi.csv", index_col=0, parse_dates=True)
        if oz_seti != "temel":
            makro = pd.read_csv(KOK / "data" / "makro_verisi.csv", index_col=0, parse_dates=True)
    else:
        from veri_indir import indir
        veri = indir()
        if oz_seti != "temel":
            import makro_indir
            makro = makro_indir.indir(veri.index)
    return veri, makro


def tahmin_uret(veri, makro=None, model_ad: str = "CNN-1D", oz_seti: str = "temel") -> dict:
    """Son 60 günlük pencereden 1/3/7/10 gün tahmini üretir.

    Dönen sözlük: tarih, bugun (fiyat), ufuklar listesi; her ufuk için
    tahmin fiyatı, % değişim ve topluluktaki 5 modelin en düşük/en yüksek tahmini.
    """
    sonuc_dir, model_dir = klasorler(oz_seti)
    setler, oz, _ = veri_setlerini_hazirla(veri, makro, seviyeler=oz_seti != "makro_fark")
    with open(sonuc_dir / "deney_bilgisi.json", encoding="utf-8") as f:
        y_std = np.array(json.load(f)["y_std"], dtype=np.float32)
    son = setler["son"]

    tahminler = []
    for yol in sorted(model_dir.glob(f"{model_ad}_tohum*.pt")):
        m = model_olustur(model_ad, len(oz))
        m.load_state_dict(torch.load(yol, map_location="cpu"))
        m.eval()
        with torch.no_grad():
            tahminler.append(m(torch.from_numpy(son.X)).numpy()[0] * y_std)
    if not tahminler:
        raise FileNotFoundError("Eğitilmiş model bulunamadı. Önce: python src/egit.py")
    tahminler = np.array(tahminler)             # (tohum, ufuk), log-getiri
    bugun = float(son.fiyat[0])

    ufuklar = []
    for j, h in enumerate(UFUKLAR):
        ort = float(tahminler[:, j].mean())
        ufuklar.append({
            "gun": h,
            "fiyat": bugun * np.exp(ort),
            "degisim_yuzde": 100 * (np.exp(ort) - 1),
            "alt": bugun * np.exp(tahminler[:, j].min()),
            "ust": bugun * np.exp(tahminler[:, j].max()),
        })
    return {"tarih": son.tarih[0], "bugun": bugun, "model_sayisi": len(tahminler), "ufuklar": ufuklar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CNN-1D", choices=["CNN-1D", "TCN"])
    ap.add_argument("--set", dest="oz_seti", default="temel", choices=OZ_SETLERI)
    ap.add_argument("--yerel", action="store_true", help="İnternetten indirmeden yerel CSV'yi kullan")
    a = ap.parse_args()

    veri, makro = veri_getir(a.oz_seti, a.yerel)
    try:
        t = tahmin_uret(veri, makro, a.model, a.oz_seti)
    except FileNotFoundError as e:
        raise SystemExit(str(e))

    print("\nGoldForecast-CNN — altın fiyatı tahmini")
    print(f"Model: {a.model}, öznitelik seti: {a.oz_seti} ({t['model_sayisi']} modelli topluluk)")
    print(f"Son veri günü: {t['tarih'].date()}   Altın: {t['bugun']:,.2f} $\n")
    print(f"{'Ufuk':>8} | {'Tahmin ($)':>11} | {'Değişim':>8} | {'Yön':>6} | Modeller arası yayılım")
    print("-" * 68)
    for u in t["ufuklar"]:
        yon = "YUKARI" if u["degisim_yuzde"] > 0 else "AŞAĞI"
        print(f"{u['gun']:>5} gün | {u['fiyat']:>11,.2f} | {u['degisim_yuzde']:>+7.2f}% | {yon:>6} | "
              f"{u['alt']:,.0f} – {u['ust']:,.0f}")
    print("\nUyarı: Akademik çalışmadır, yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()
