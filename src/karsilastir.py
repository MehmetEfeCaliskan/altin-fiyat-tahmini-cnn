"""
7. ADIM: MAKRO VERİ GERÇEKTEN İŞE YARADI MI? (ablasyon çalışması)

Önce üç deneyin eğitilmiş olması gerekir:
  python src/egit.py --set temel
  python src/egit.py --set makro
  python src/egit.py --set makro_fark
Çalıştırma:  python src/karsilastir.py
Çıktılar (results/karsilastirma/):
  dogrulama_secimi.csv   -> model seçimi için doğrulama kaybı (test'e BAKILMADAN)
  test_karsilastirma.csv -> her set x model x ufuk: beceri, yön, DM (naife ve temele karşı), PT
  oznitelik_onemi.csv/png -> permütasyon önemi: model hangi veri grubuna dayanıyor?
  beceri_karsilastirma.png

Permütasyon önemi nedir?
  Bir öznitelik grubunun (ör. "Fed ve faizler") değerleri örnekler arasında rastgele
  karıştırılır; bu, o bilginin modelden "silinmesi" demektir. Hata ne kadar artarsa
  model o gruba o kadar dayanıyor demektir. Artış ~0 ise model o veriyi kullanmıyordur.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from egit import OZ_SETLERI, ag_tahmin, klasorler, veri_yukle
from metrikler import diebold_mariano, pesaran_timmermann
from modeller import model_olustur
from ozellikler import UFUKLAR, veri_setlerini_hazirla

KOK = Path(__file__).resolve().parent.parent
CIKTI = KOK / "results" / "karsilastirma"
MODELLER = ["Ridge", "CNN-1D", "TCN"]
SET_AD = {"temel": "Temel (12)", "makro": "Makro (23)", "makro_fark": "Makro, yalnız değişim (20)"}

GRUPLAR = {
    "Altın teknik": ["altin_getiri", "altin_ort20_uzaklik", "altin_ort50_uzaklik", "altin_oynaklik5",
                     "altin_oynaklik20", "altin_rsi14", "altin_gumus_orani"],
    "Gümüş ve petrol": ["gumus_getiri", "petrol_getiri"],
    "Dolar endeksi": ["dolar_endeksi_getiri"],
    "Fed ve faizler": ["faiz_degisim", "fed_faizi", "fed_degisim_60g", "faiz_3ay_degisim",
                       "reel_faiz", "reel_faiz_degisim", "enflasyon_bekl_degisim"],
    "Borsalar ve VIX": ["sp500_getiri", "dax_getiri", "nikkei_getiri", "bist100_getiri",
                        "vix_log", "vix_degisim"],
}


def tahminleri_yukle(oz_seti):
    d = np.load(klasorler(oz_seti)[0] / "test_tahminleri.npz")
    return d, {m: d[f"tahmin_{m}"] for m in d["modeller"]}


def dogrulama_tablosu():
    satir = []
    for s in OZ_SETLERI:
        bilgi = json.load(open(klasorler(s)[0] / "deney_bilgisi.json", encoding="utf-8"))["modeller"]
        for m, b in bilgi.items():
            satir.append({"Set": SET_AD[s], "Model": m, "Dogrulama_MSE": b["dogrulama_mse_topluluk"]})
    veri, _ = veri_yukle("temel")
    st, _, _ = veri_setlerini_hazirla(veri)
    naif = float(np.mean((st["dogrulama"].y / st["egitim"].y.std(axis=0)) ** 2))
    satir.append({"Set": "—", "Model": "Naif", "Dogrulama_MSE": naif})
    t = pd.DataFrame(satir)
    t["Naife_gore_%"] = 100 * (1 - t["Dogrulama_MSE"] / naif)
    return t


def test_tablosu():
    temel_d, temel_t = tahminleri_yukle("temel")
    satir = []
    for s in OZ_SETLERI:
        d, t = tahminleri_yukle(s)
        assert np.array_equal(d["tarih"], temel_d["tarih"]), "test günleri aynı olmalı"
        y, p = d["gercek_getiri"], d["fiyat"]
        for j, h in enumerate(UFUKLAR):
            gercek = p * np.exp(y[:, j])
            naif_hata = p - gercek
            for m in MODELLER:
                hata = p * np.exp(t[m][:, j]) - gercek
                temel_hata = p * np.exp(temel_t[m][:, j]) - gercek
                r = {"Set": SET_AD[s], "Model": m, "Ufuk_gun": h,
                     "Beceri_vs_Naif_%": 100 * (1 - np.sqrt(np.mean(hata ** 2)) / np.sqrt(np.mean(naif_hata ** 2))),
                     "Yon_Dogrulugu_%": 100 * np.mean(np.sign(t[m][:, j]) == np.sign(y[:, j])),
                     "DM_p_vs_Naif": diebold_mariano(hata, naif_hata, h)[1],
                     "PT_yon_p": pesaran_timmermann(y[::h, j], t[m][::h, j])}
                if s != "temel":
                    r["DM_p_vs_Temel"] = diebold_mariano(hata, temel_hata, h)[1]
                satir.append(r)
    return pd.DataFrame(satir)


def permutasyon_onemi(oz_seti="makro", tekrar=10):
    """Her grup için: karıştırınca ölçekli MSE yüzde kaç artıyor (5 tohum ortalaması)."""
    veri, makro = veri_yukle(oz_seti)
    setler, oz_adlari, _ = veri_setlerini_hazirla(veri, makro, seviyeler=oz_seti != "makro_fark")
    y_std = np.array(json.load(open(klasorler(oz_seti)[0] / "deney_bilgisi.json", encoding="utf-8"))["y_std"], dtype=np.float32)
    rng = np.random.default_rng(0)
    satir = []
    for model_ad in ["CNN-1D", "TCN"]:
        modeller = []
        for yol in sorted(klasorler(oz_seti)[1].glob(f"{model_ad}_tohum*.pt")):
            m = model_olustur(model_ad, len(oz_adlari))
            m.load_state_dict(torch.load(yol)); m.eval()
            modeller.append(m)
        tahmin = lambda X: np.mean([ag_tahmin(m, X, y_std) for m in modeller], axis=0) / y_std
        for kume in ["dogrulama", "test"]:
            X, y = setler[kume].X, setler[kume].y / y_std
            taban = np.mean((tahmin(X) - y) ** 2)
            for grup, ozler in GRUPLAR.items():
                ix = [oz_adlari.index(o) for o in ozler if o in oz_adlari]
                artislar = []
                for _ in range(tekrar):
                    Xp = X.copy()
                    Xp[:, ix, :] = X[rng.permutation(len(X))][:, ix, :]
                    artislar.append(100 * (np.mean((tahmin(Xp) - y) ** 2) / taban - 1))
                satir.append({"Model": model_ad, "Kume": kume, "Grup": grup, "Oznitelik_sayisi": len(ix),
                              "MSE_artisi_%": float(np.mean(artislar)), "Std": float(np.std(artislar))})
    return pd.DataFrame(satir)


def grafikler(test, onem):
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})
    renk = {SET_AD["temel"]: "#9E9E9E", SET_AD["makro"]: "#0072B2", SET_AD["makro_fark"]: "#56B4E9"}

    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, m in zip(axs, MODELLER):
        piv = test[test.Model == m].pivot(index="Ufuk_gun", columns="Set", values="Beceri_vs_Naif_%")
        piv = piv[[SET_AD[s] for s in OZ_SETLERI]]
        piv.plot.bar(ax=ax, rot=0, color=[renk[c] for c in piv.columns], legend=(m == "Ridge"))
        ax.axhline(0, color="k", lw=1)
        ax.set(title=m, xlabel="Ufuk (gün)", ylabel="Naife göre beceri (%)")
    fig.suptitle("Makro veri eklemek test döneminde (2023–2026) tahmini iyileştirdi mi?")
    fig.tight_layout(); fig.savefig(CIKTI / "beceri_karsilastirma.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ax, m in zip(axs, ["CNN-1D", "TCN"]):
        d = onem[onem.Model == m].pivot(index="Grup", columns="Kume", values="MSE_artisi_%")
        d = d.loc[list(GRUPLAR)][["dogrulama", "test"]]
        d.plot.barh(ax=ax, color=["#56B4E9", "#0072B2"])
        ax.axvline(0, color="k", lw=1); ax.invert_yaxis()
        ax.set(title=f"{m} (makro set): grup karıştırılınca MSE artışı", xlabel="MSE artışı (%)", ylabel="")
    fig.tight_layout(); fig.savefig(CIKTI / "oznitelik_onemi.png"); plt.close(fig)


def main():
    CIKTI.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    dog = dogrulama_tablosu()
    dog.to_csv(CIKTI / "dogrulama_secimi.csv", index=False, float_format="%.4f")
    print("Doğrulama kaybı (model seçimi buna göre yapılır):\n", dog.round(4).to_string(index=False))

    test = test_tablosu()
    test.to_csv(CIKTI / "test_karsilastirma.csv", index=False, float_format="%.4f")
    print("\nTest dönemi:\n", test.round(3).to_string(index=False))

    onem = permutasyon_onemi("makro")
    onem.to_csv(CIKTI / "oznitelik_onemi.csv", index=False, float_format="%.3f")
    print("\nPermütasyon önemi (makro set):\n", onem.round(2).to_string(index=False))

    grafikler(test, onem)
    print(f"\nKaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
