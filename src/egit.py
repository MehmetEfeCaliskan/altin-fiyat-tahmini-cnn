"""
5. ADIM: EĞİTİM + DEĞERLENDİRME (tüm deney tek komutla)

Çalıştırma:  python src/egit.py               (temel deney: 12 piyasa özniteliği)
             python src/egit.py --set makro   (temel + 11 makro öznitelik = 23)
             python src/egit.py --set makro_fark  (seviyeler hariç, yalnız değişimler = 20)
Çıktılar (temel -> results/ ve modeller/, makro -> results/makro/ ve modeller/makro/):
  metrikler.csv          -> her model x her ufuk için tüm ölçütler
  test_tahminleri.npz    -> test tahminleri (karsilastir.py kullanır)
  *.png                  -> grafikler (rapora/sunuma koyulacak)
  *.pt                   -> eğitilmiş ağırlıklar (tahmin_et.py kullanır)

Eğitim stratejisi:
  - Kayıp: MSE (hedefler her ufuk için eğitim std'sine bölünür -> 4 çıktı dengeli öğrenir)
  - Optimizasyon: AdamW + öğrenme oranı azaltma
  - Erken durdurma: doğrulama kaybı 15 epoch iyileşmezse dur, en iyi ağırlığı geri yükle
  - Topluluk (ensemble): Her mimari 5 farklı rastgele tohumla eğitilir, tahminlerin
    ortalaması alınır -> tek bir şanslı/şanssız başlangıca bağlı kalmayız.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from torch.utils.data import DataLoader, TensorDataset

from metrikler import diebold_mariano, fiyat_metrikleri, pesaran_timmermann
from modeller import model_olustur, parametre_sayisi
from ozellikler import UFUKLAR, veri_setlerini_hazirla

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "results"
MODEL_DIR = KOK / "modeller"


OZ_SETLERI = ["temel", "makro", "makro_fark"]


def klasorler(oz_seti: str):
    """Temel deney eski yerlerinde kalır; makro deney alt klasörlere yazılır."""
    return (SONUC, MODEL_DIR) if oz_seti == "temel" else (SONUC / oz_seti, MODEL_DIR / oz_seti)


def veri_yukle(oz_seti: str):
    veri = pd.read_csv(KOK / "data" / "piyasa_verisi.csv", index_col=0, parse_dates=True)
    makro = None
    if oz_seti.startswith("makro"):
        makro = pd.read_csv(KOK / "data" / "makro_verisi.csv", index_col=0, parse_dates=True)
    return veri, makro
TOHUMLAR = [0, 1, 2, 3, 4]
CNN_MODELLERI = ["CNN-1D", "TCN"]
MAKS_EPOCH, SABIR, BATCH, LR = 150, 15, 64, 1e-3


def tohum_ayarla(s):
    torch.manual_seed(s)
    np.random.seed(s)


def ag_egit(ad, setler, y_std, tohum):
    tohum_ayarla(tohum)
    e, d = setler["egitim"], setler["dogrulama"]
    model = model_olustur(ad, e.X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    zam = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    kayip_f = torch.nn.MSELoss()

    yuk = DataLoader(TensorDataset(torch.from_numpy(e.X), torch.from_numpy(e.y / y_std)),
                     batch_size=BATCH, shuffle=True)
    Xd, yd = torch.from_numpy(d.X), torch.from_numpy(d.y / y_std)

    en_iyi, en_iyi_kayip, bekle, gecmis = None, np.inf, 0, {"egitim": [], "dogrulama": []}
    for ep in range(MAKS_EPOCH):
        model.train()
        top = 0.0
        for xb, yb in yuk:
            opt.zero_grad()
            kayip = kayip_f(model(xb), yb)
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            top += kayip.item() * len(xb)
        model.eval()
        with torch.no_grad():
            dk = kayip_f(model(Xd), yd).item()
        gecmis["egitim"].append(top / len(e.X))
        gecmis["dogrulama"].append(dk)
        zam.step(dk)
        if dk < en_iyi_kayip - 1e-5:
            en_iyi_kayip, en_iyi, bekle = dk, copy.deepcopy(model.state_dict()), 0
        else:
            bekle += 1
            if bekle >= SABIR:
                break
    model.load_state_dict(en_iyi)
    model.eval()
    gecmis["en_iyi_dogrulama"] = en_iyi_kayip
    return model, gecmis


def ag_tahmin(model, X, y_std):
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy() * y_std


def ridge_egit(setler, son_gun=20):
    duz = lambda s: s.X[:, :, -son_gun:].reshape(len(s.X), -1)
    m = RidgeCV(alphas=np.logspace(-1, 4, 20))
    m.fit(duz(setler["egitim"]), setler["egitim"].y)
    return lambda s: m.predict(duz(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="oz_seti", default="temel", choices=OZ_SETLERI)
    oz_seti = ap.parse_args().oz_seti
    sonuc_dir, model_dir = klasorler(oz_seti)
    sonuc_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    veri, makro = veri_yukle(oz_seti)
    setler, oz_adlari, _ = veri_setlerini_hazirla(veri, makro, seviyeler=oz_seti != "makro_fark")
    print(f"Öznitelik seti: {oz_seti}")
    for ad in ["egitim", "dogrulama", "test"]:
        s = setler[ad]
        print(f"{ad:10s}: {len(s.X):5d} örnek  {s.tarih.min().date()} -> {s.tarih.max().date()}")
    print(f"Girdi şekli: (öznitelik={len(oz_adlari)}, pencere={setler['egitim'].X.shape[2]})\n")

    y_std = setler["egitim"].y.std(axis=0).astype(np.float32)
    test = setler["test"]
    tahminler = {"Naif": np.zeros_like(test.y)}            # getiri = 0 -> fiyat değişmez
    # Sürüklenme (drift): eğitimdeki ortalama getiri -> "altın hep biraz yükselir"
    tahminler["Drift"] = np.tile(setler["egitim"].y.mean(axis=0), (len(test.y), 1))
    tahminler["Ridge"] = ridge_egit(setler)(test)

    gecmisler, bilgi = {}, {}
    for ad in CNN_MODELLERI:
        t0 = time.time()
        tt, dt = [], []
        for tohum in TOHUMLAR:
            model, gecmis = ag_egit(ad, setler, y_std, tohum)
            tt.append(ag_tahmin(model, test.X, y_std))
            dt.append(ag_tahmin(model, setler["dogrulama"].X, y_std) / y_std)
            torch.save(model.state_dict(), model_dir / f"{ad}_tohum{tohum}.pt")
            gecmisler.setdefault(ad, []).append(gecmis)
        tahminler[ad] = np.mean(tt, axis=0)
        bilgi[ad] = {"parametre": parametre_sayisi(model), "sure_sn": round(time.time() - t0, 1),
                     "ort_epoch": float(np.mean([len(g["egitim"]) for g in gecmisler[ad]])),
                     "dogrulama_mse_tohum_ort": float(np.mean([g["en_iyi_dogrulama"] for g in gecmisler[ad]])),
                     "dogrulama_mse_topluluk": float(np.mean(
                         (np.mean(dt, axis=0) - setler["dogrulama"].y / y_std) ** 2))}
        print(f"{ad}: {bilgi[ad]['parametre']:,} parametre, {bilgi[ad]['sure_sn']} sn, "
              f"ort. {bilgi[ad]['ort_epoch']:.0f} epoch")

    # ---- Değerlendirme: log-getiri -> fiyat ----
    satirlar = []
    for j, h in enumerate(UFUKLAR):
        gercek = test.fiyat * np.exp(test.y[:, j])
        naif_hata = test.fiyat - gercek
        for ad, ty in tahminler.items():
            tahmin = test.fiyat * np.exp(ty[:, j])
            m = fiyat_metrikleri(gercek, tahmin, test.fiyat)
            m.update(Model=ad, Ufuk_gun=h)
            m["Beceri_vs_Naif_%"] = 100 * (1 - m["RMSE"] / np.sqrt(np.mean(naif_hata ** 2)))
            if ad != "Naif":
                _, m["DM_p_degeri"] = diebold_mariano(tahmin - gercek, naif_hata, h)
            if ad not in ("Naif", "Drift"):
                # örtüşmeyen alt örnek (her h günde bir) -> dürüst p-değeri
                m["PT_yon_p_degeri"] = pesaran_timmermann(test.y[::h, j], ty[::h, j])
            satirlar.append(m)
    tablo = pd.DataFrame(satirlar)[["Ufuk_gun", "Model", "MAE", "RMSE", "MAPE_%", "Yon_Dogrulugu_%",
                                    "Beceri_vs_Naif_%", "DM_p_degeri", "PT_yon_p_degeri"]]
    tablo.to_csv(sonuc_dir / "metrikler.csv", index=False, float_format="%.4f")
    np.savez(sonuc_dir / "test_tahminleri.npz", gercek_getiri=test.y, fiyat=test.fiyat,
             tarih=test.tarih.values.astype("datetime64[D]"), modeller=np.array(list(tahminler)),
             **{f"tahmin_{ad}": ty for ad, ty in tahminler.items()})
    json.dump({"oznitelik_seti": oz_seti, "oznitelikler": oz_adlari, "y_std": y_std.tolist(), "modeller": bilgi,
               "test_donemi": [str(test.tarih.min().date()), str(test.tarih.max().date())],
               "test_ornek": len(test.X)}, open(sonuc_dir / "deney_bilgisi.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    pd.set_option("display.width", 200)
    print("\n", tablo.round(3).to_string(index=False))

    grafikler(veri, setler, tahminler, gecmisler, tablo, sonuc_dir)


def grafikler(veri, setler, tahminler, gecmisler, tablo, SONUC):
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})
    renk = {"Naif": "#888888", "Drift": "#009E73", "Ridge": "#E69F00", "CNN-1D": "#0072B2", "TCN": "#D55E00"}

    # 1) Veri ve bölmeler
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(veri.index, veri["altin"], color="goldenrod", lw=1)
    for ad, c in [("egitim", "#0072B2"), ("dogrulama", "#009E73"), ("test", "#D55E00")]:
        t = setler[ad].tarih
        ax.axvspan(t.min(), t.max(), alpha=0.12, color=c, label=f"{ad} ({len(t)} örnek)")
    ax.set(title="Altın fiyatı (ons/USD) ve kronolojik veri bölmesi", ylabel="USD")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(SONUC / "1_veri_ve_bolmeler.png"); plt.close(fig)

    # 2) Öğrenme eğrileri (tohum 0)
    fig, axs = plt.subplots(1, len(gecmisler), figsize=(11, 3.5))
    for ax, (ad, g) in zip(axs, gecmisler.items()):
        ax.plot(g[0]["egitim"], label="eğitim"); ax.plot(g[0]["dogrulama"], label="doğrulama")
        ax.set(title=f"{ad} öğrenme eğrisi", xlabel="epoch", ylabel="MSE (ölçekli)"); ax.legend()
    fig.tight_layout(); fig.savefig(SONUC / "2_ogrenme_egrileri.png"); plt.close(fig)

    # 3) Test dönemi: gerçek vs tahmin, her ufuk
    test = setler["test"]
    fig, axs = plt.subplots(len(UFUKLAR), 1, figsize=(11, 11), sharex=True)
    for j, (ax, h) in enumerate(zip(axs, UFUKLAR)):
        hedef_tarih = test.tarih  # tahmin t'de yapılır, t+h'yi hedefler
        ax.plot(hedef_tarih, test.fiyat * np.exp(test.y[:, j]), color="black", lw=1.2, label=f"Gerçek (t+{h})")
        for ad in ["Naif", "CNN-1D", "TCN"]:
            ax.plot(hedef_tarih, test.fiyat * np.exp(tahminler[ad][:, j]), lw=0.9, alpha=0.8,
                    color=renk[ad], label=ad)
        ax.set(title=f"{h} gün sonrası tahmini (test dönemi)", ylabel="USD"); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(SONUC / "3_test_tahminleri.png"); plt.close(fig)

    # 4) Yakın plan: son 120 gün, 7 günlük ufuk
    j = UFUKLAR.index(7); son = slice(-120, None)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(test.tarih[son], (test.fiyat * np.exp(test.y[:, j]))[son], color="black", lw=1.5, label="Gerçek")
    for ad in ["Naif", "Ridge", "CNN-1D", "TCN"]:
        ax.plot(test.tarih[son], (test.fiyat * np.exp(tahminler[ad][:, j]))[son], color=renk[ad], lw=1, label=ad)
    ax.set(title="7 gün sonrası tahmini — son 120 işlem günü (yakın plan)", ylabel="USD"); ax.legend()
    fig.tight_layout(); fig.savefig(SONUC / "4_yakin_plan_7gun.png"); plt.close(fig)

    # 5) Metrik karşılaştırma
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, met, bas in [(axs[0], "MAPE_%", "MAPE (%) — düşük daha iyi"),
                         (axs[1], "Yon_Dogrulugu_%", "Yön doğruluğu (%) — %50 = yazı-tura")]:
        piv = tablo.pivot(index="Ufuk_gun", columns="Model", values=met)
        modeller = [m for m in ["Naif", "Drift", "Ridge", "CNN-1D", "TCN"] if m in piv and piv[m].notna().any()]
        piv[modeller].plot.bar(ax=ax, color=[renk[m] for m in modeller], rot=0)
        ax.set(title=bas, xlabel="Ufuk (gün)")
        if met.startswith("Yon"):
            ax.axhline(50, color="k", ls="--", lw=1); ax.set_ylim(40, 65)
    fig.tight_layout(); fig.savefig(SONUC / "5_metrik_karsilastirma.png"); plt.close(fig)
    print(f"\nGrafikler: {SONUC}")


if __name__ == "__main__":
    main()
