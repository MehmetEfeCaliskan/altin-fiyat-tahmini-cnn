"""
2. ADIM: ÖZNİTELİK (FEATURE) ÇIKARMA VE VERİ SETİ HAZIRLAMA

Temel fikir:
  Model ham fiyatı (ör. 2650 $) değil, GETİRİYİ (yüzde değişimi) tahmin eder.
  Çünkü fiyat seviyesi zamanla çok değişir (2005'te 430 $, 2026'da 4000+ $);
  eğitimde hiç görülmemiş seviyelere model genelleme yapamaz. Getiri ise
  her dönemde benzer ölçektedir (durağan seri).

  Hedef:  y_h = ln(P[t+h] / P[t])   h ∈ {1, 3, 7, 10} işlem günü
  Fiyat tahmini sonra geri çevrilir:  P̂[t+h] = P[t] * exp(ŷ_h)

Girdi:
  Her t günü için son PENCERE (60) günün öznitelik matrisi -> şekil (öznitelik, 60)
  Bu, 1B-CNN'in "görüntüsü"dür: zaman ekseni üzerinde kayan filtreler örüntü arar.

Veri sızıntısını (data leakage) önlemek için:
  - Tüm öznitelikler yalnızca t ve öncesindeki bilgiyle hesaplanır.
  - Ölçekleme (StandardScaler) SADECE eğitim verisiyle fit edilir.
  - Eğitim/doğrulama/test kronolojik ayrılır; aralara UFUK kadar boşluk bırakılır.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

UFUKLAR = [1, 3, 7, 10]
PENCERE = 60

# Kronolojik bölme (test dönemi en yeni veridir; model onu hiç görmez)
EGITIM_BITIS = "2020-12-31"
DOGRULAMA_BITIS = "2022-12-31"


def rsi(seri: pd.Series, n: int = 14) -> pd.Series:
    fark = seri.diff()
    kazanc = fark.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    kayip = (-fark.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + kazanc / kayip)


def oznitelik_cikar(veri: pd.DataFrame) -> pd.DataFrame:
    o = pd.DataFrame(index=veri.index)
    # Günlük log-getiriler (her piyasa için)
    for s in ["altin", "gumus", "dolar_endeksi", "petrol", "sp500"]:
        o[f"{s}_getiri"] = np.log(veri[s]).diff()
    o["faiz_degisim"] = veri["faiz_10y"].diff()          # faiz zaten yüzde -> fark yeterli

    a = veri["altin"]
    la = np.log(a)
    o["altin_ort20_uzaklik"] = la - la.rolling(20).mean()   # kısa vadeli trend
    o["altin_ort50_uzaklik"] = la - la.rolling(50).mean()   # orta vadeli trend
    o["altin_oynaklik5"] = o["altin_getiri"].rolling(5).std()
    o["altin_oynaklik20"] = o["altin_getiri"].rolling(20).std()
    o["altin_rsi14"] = rsi(a) / 100
    o["altin_gumus_orani"] = np.log(a / veri["gumus"])
    return o


# Seviye öznitelikleri: test döneminde eğitimde görülmemiş seviyelere çıkabilirler
# (ör. 2023'te Fed faizi %5,5). "makro_fark" seti bunları dışarıda bırakır.
MAKRO_SEVIYELER = ["fed_faizi", "reel_faiz", "vix_log"]


def makro_oznitelik_cikar(makro: pd.DataFrame, seviyeler: bool = True) -> pd.DataFrame:
    """Hocanın önerisiyle eklenen makroekonomik öznitelikler (11 adet, seviyesiz 8 adet)."""
    o = pd.DataFrame(index=makro.index)
    # Fed ve faizler
    o["fed_faizi"] = makro["fed_faizi"]                                       # politika faizi seviyesi
    o["fed_degisim_60g"] = makro["fed_faizi"] - makro["fed_faizi"].shift(60)  # son ~3 ayda faiz artırım/indirim
    o["faiz_3ay_degisim"] = makro["faiz_3ay"].diff()                          # Fed beklentisindeki günlük değişim
    o["reel_faiz"] = makro["reel_faiz_10y"]                                   # reel faiz seviyesi
    o["reel_faiz_degisim"] = makro["reel_faiz_10y"].diff()
    o["enflasyon_bekl_degisim"] = makro["enflasyon_beklentisi"].diff()
    # Korku endeksi (seviye log'u durağana yakındır)
    o["vix_log"] = np.log(makro["vix"])
    o["vix_degisim"] = np.log(makro["vix"]).diff()
    # Diğer borsalar
    for s in ["dax", "nikkei", "bist100"]:
        o[f"{s}_getiri"] = np.log(makro[s]).diff()
    return o if seviyeler else o.drop(columns=MAKRO_SEVIYELER)


def hedef_cikar(fiyat: pd.Series) -> pd.DataFrame:
    lf = np.log(fiyat)
    return pd.DataFrame({f"h{h}": lf.shift(-h) - lf for h in UFUKLAR}, index=fiyat.index)


@dataclass
class VeriSeti:
    X: np.ndarray          # (N, öznitelik, PENCERE)
    y: np.ndarray          # (N, len(UFUKLAR))  log-getiri
    fiyat: np.ndarray      # (N,)  t günündeki fiyat (geri çevirmek için)
    tarih: pd.DatetimeIndex


def pencerele(O: np.ndarray, Y: np.ndarray, F: np.ndarray, tarihler, idx) -> VeriSeti:
    X = np.stack([O[i - PENCERE + 1: i + 1].T for i in idx]).astype(np.float32)
    return VeriSeti(X, Y[idx].astype(np.float32), F[idx], tarihler[idx])


def veri_setlerini_hazirla(veri: pd.DataFrame, makro: pd.DataFrame | None = None, seviyeler: bool = True):
    """makro=None -> temel (12 öznitelik); makro -> 23; makro + seviyeler=False -> 20."""
    oz = oznitelik_cikar(veri)
    if makro is not None:
        oz = oz.join(makro_oznitelik_cikar(makro.reindex(veri.index), seviyeler))
    hedef = hedef_cikar(veri["altin"])
    gecerli = oz.notna().all(axis=1)
    oz, hedef, fiyat = oz[gecerli], hedef[gecerli], veri["altin"][gecerli]
    tarih = oz.index

    maks_h = max(UFUKLAR)
    n = len(tarih)
    tum = np.arange(PENCERE - 1, n)
    hedef_var = hedef.notna().all(axis=1).values

    e_son = tarih.searchsorted(pd.Timestamp(EGITIM_BITIS), side="right")
    d_son = tarih.searchsorted(pd.Timestamp(DOGRULAMA_BITIS), side="right")
    # Boşluk (purge): eğitimin son örneğinin hedefi doğrulamaya taşmasın
    egitim_idx = tum[(tum < e_son - maks_h)]
    dogrulama_idx = tum[(tum >= e_son) & (tum < d_son - maks_h)]
    test_idx = tum[(tum >= d_son) & hedef_var[tum]]

    olcek = StandardScaler().fit(oz.values[: e_son])  # sadece eğitim dönemi!
    O = olcek.transform(oz.values)
    Y, F = hedef.values, fiyat.values

    setler = {ad: pencerele(O, Y, F, tarih, ix) for ad, ix in
              [("egitim", egitim_idx), ("dogrulama", dogrulama_idx), ("test", test_idx)]}
    # En son pencere: gerçek geleceğe yönelik tahmin için (hedefi henüz bilinmiyor)
    son = np.array([n - 1])
    setler["son"] = VeriSeti(np.stack([O[n - PENCERE:].T]).astype(np.float32),
                             np.full((1, len(UFUKLAR)), np.nan, np.float32), F[son], tarih[son])
    return setler, list(oz.columns), olcek
