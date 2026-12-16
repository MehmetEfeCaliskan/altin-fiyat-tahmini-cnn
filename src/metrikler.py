"""
4. ADIM: BAŞARIM ÖLÇÜTLERİ

  MAE   (Ortalama Mutlak Hata)       : Ortalama kaç $ yanıldık?           -> düşük iyi
  RMSE  (Kök Ortalama Kare Hata)     : Büyük hataları daha çok cezalar    -> düşük iyi
  MAPE  (Ort. Mutlak Yüzde Hata)     : Fiyata oranla yüzde kaç yanıldık?  -> düşük iyi
  Yön Doğruluğu                       : Yükseliş/düşüşü doğru bildik mi?   -> %50 = yazı-tura
  Beceri (Skill) = 1 - RMSE_model / RMSE_naif
        > 0 ise model naif tahminden daha iyi, < 0 ise daha kötü.
  Diebold-Mariano testi: İki modelin hata farkı istatistiksel olarak anlamlı mı?
        p < 0.05 ise fark tesadüf değildir.
"""
import numpy as np
from scipy import stats


def fiyat_metrikleri(gercek, tahmin, bugun):
    hata = tahmin - gercek
    m = {
        "MAE": np.mean(np.abs(hata)),
        "RMSE": np.sqrt(np.mean(hata ** 2)),
        "MAPE_%": 100 * np.mean(np.abs(hata) / gercek),
    }
    gercek_yon = np.sign(gercek - bugun)
    tahmin_yon = np.sign(tahmin - bugun)
    m["Yon_Dogrulugu_%"] = 100 * np.mean(gercek_yon == tahmin_yon) if np.any(tahmin_yon != 0) else np.nan
    return m


def diebold_mariano(hata1, hata2, h):
    """H0: iki tahminin doğruluğu eşit. Kare hata kaybı, h-1 gecikmeli HAC varyans
    ve Harvey-Leybourne-Newbold (1997) küçük örnek düzeltmesi."""
    d = hata1 ** 2 - hata2 ** 2
    n = len(d)
    d_ort = d.mean()
    gamma = [np.mean((d[k:] - d_ort) * (d[: n - k] - d_ort)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d_ort / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return dm, p


def pesaran_timmermann(gercek_getiri, tahmin_getiri):
    """Yön tahmini testi. H0: tahmin edilen yön ile gerçek yön bağımsız (model yönü bilemiyor).
    'Fiyat zaten çoğunlukla yükseldi' etkisini hesaba katar. p < 0.05 -> yön bilgisi var.
    Not: Çok günlük ufuklarda örnekler örtüştüğü için p-değeri iyimser olabilir."""
    y, x = gercek_getiri > 0, tahmin_getiri > 0
    n = len(y)
    py, px = y.mean(), x.mean()
    p_hat = np.mean(y == x)
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if v_hat - v_star <= 0:
        return np.nan
    return float(stats.norm.sf((p_hat - p_star) / np.sqrt(v_hat - v_star)))
