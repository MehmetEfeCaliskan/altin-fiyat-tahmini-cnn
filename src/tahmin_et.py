"""
6. ADIM: GERÇEK TAHMİN (sunum/demo için)

En güncel veriyi indirir, eğitilmiş CNN topluluğunu yükler ve
1, 3, 7, 10 işlem günü sonrası için altın fiyatı tahmini üretir.

Çalıştırma:  python src/tahmin_et.py            (güncel veriyi indirir)
             python src/tahmin_et.py --yerel    (data/piyasa_verisi.csv'yi kullanır)
             python src/tahmin_et.py --model TCN
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeller import model_olustur
from ozellikler import UFUKLAR, veri_setlerini_hazirla

KOK = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CNN-1D", choices=["CNN-1D", "TCN"])
    ap.add_argument("--yerel", action="store_true", help="İnternetten indirmeden yerel CSV'yi kullan")
    a = ap.parse_args()

    if a.yerel:
        veri = pd.read_csv(KOK / "data" / "piyasa_verisi.csv", index_col=0, parse_dates=True)
    else:
        from veri_indir import indir
        veri = indir()

    setler, oz, _ = veri_setlerini_hazirla(veri)
    bilgi = json.load(open(KOK / "results" / "deney_bilgisi.json"))
    y_std = np.array(bilgi["y_std"], dtype=np.float32)
    son = setler["son"]

    tahminler = []
    for yol in sorted((KOK / "modeller").glob(f"{a.model}_tohum*.pt")):
        m = model_olustur(a.model, len(oz))
        m.load_state_dict(torch.load(yol))
        m.eval()
        with torch.no_grad():
            tahminler.append(m(torch.from_numpy(son.X)).numpy()[0] * y_std)
    if not tahminler:
        raise SystemExit("Eğitilmiş model bulunamadı. Önce: python src/egit.py")
    tahminler = np.array(tahminler)             # (tohum, ufuk)
    bugun = float(son.fiyat[0])

    print(f"\nModel: {a.model} ({len(tahminler)} modelli topluluk)")
    print(f"Son veri günü: {son.tarih[0].date()}   Altın: {bugun:,.2f} $\n")
    print(f"{'Ufuk':>8} | {'Tahmin ($)':>11} | {'Değişim':>8} | {'Yön':>6} | Modeller arası yayılım")
    print("-" * 68)
    for j, h in enumerate(UFUKLAR):
        ort = tahminler[:, j].mean()
        fiyat = bugun * np.exp(ort)
        alt, ust = bugun * np.exp(tahminler[:, j].min()), bugun * np.exp(tahminler[:, j].max())
        yon = "YUKARI" if ort > 0 else "AŞAĞI"
        print(f"{h:>5} gün | {fiyat:>11,.2f} | {100 * (np.exp(ort) - 1):>+7.2f}% | {yon:>6} | {alt:,.0f} – {ust:,.0f}")
    print("\nUyarı: Akademik çalışmadır, yatırım tavsiyesi değildir.")


if __name__ == "__main__":
    main()
