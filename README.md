# GoldForecast-CNN

**Zaman Serisi Verileriyle Derin Öğrenme Tabanlı Altın Fiyatı Tahmin Modeli**

Altın fiyatının (ons/USD) **1, 3, 7 ve 10 işlem günü** sonrası için 1 boyutlu evrişimli sinir ağlarıyla
(CNN-1D ve TCN) tahmin edilmesi ve başarımın istatistiksel olarak ölçülmesi.

## Proje akışı

| Adım | Dosya | Ne yapar? |
|---|---|---|
| 1. Veri | `src/veri_indir.py` | Yahoo Finance'ten 2005–2026 arası günlük altın, gümüş, dolar endeksi, 10 yıllık faiz, petrol, S&P 500 verisini indirir |
| 2. Öznitelik | `src/ozellikler.py` | Getiriler, trend, oynaklık, RSI vb. 12 öznitelik; 60 günlük kayan pencereler; kronolojik bölme |
| 3. Model | `src/modeller.py` | CNN-1D, TCN (dilated causal CNN) |
| 4. Ölçüm | `src/metrikler.py` | MAE, RMSE, MAPE, yön doğruluğu, Diebold-Mariano, Pesaran-Timmermann |
| 5. Eğitim | `src/egit.py` | Tüm modelleri eğitir, test eder, tabloyu ve grafikleri üretir |
| 6. Tahmin | `src/tahmin_et.py` | Güncel veriyle gelecek 1/3/7/10 gün tahmini |
| 1b. Makro veri | `src/makro_indir.py` | Fed faizi, reel faiz, enflasyon beklentisi (FRED); 3 aylık faiz, VIX, DAX, Nikkei, BIST 100 (Yahoo) |
| 7. Ablasyon | `src/karsilastir.py` | Temel ve makro deneylerin karşılaştırması + permütasyon önemi |
| 8. Arayüz | `app.py`, `baslat.bat` | Tarayıcıda çalışan sunum arayüzü (Streamlit); Windows için çift tıkla başlatıcı |

## Sunum arayüzü (Windows, tek tıkla)

1. [python.org](https://www.python.org/downloads/) adresinden **Python 3.12** kurun; kurulumun ilk ekranında
   **"Add Python to PATH"** kutusunu işaretleyin.
2. Depoyu indirin (GitHub → Code → Download ZIP). ZIP'e sağ tıklayıp **Tümünü ayıkla** deyin ve
   `C:\GoldForecast` gibi **kısa bir klasöre** çıkarın (ZIP'in içinden çalıştırmayın).
3. **`baslat.bat`** dosyasına çift tıklayın. İlk açılışta kütüphaneleri kurar (internet gerekir, 5–10 dk);
   sonraki açılışlar birkaç saniye sürer. Tarayıcıda `http://localhost:8501` açılır.

Arayüzde (`app.py`, Streamlit) dört sekme var: **Canlı tahmin**, **Test sonuçları**, **Makro veri deneyi**,
**Proje hakkında**. Soldaki menüden model (CNN-1D/TCN), öznitelik seti ve veri kaynağı seçilir. İnternet
yoksa veya Yahoo engelliyse **"Depodaki veri (çevrimdışı)"** seçeneği depodaki hazır veriyle çalışır.

Linux/macOS: `pip install -r requirements.txt && streamlit run app.py`

## Kurulum ve çalıştırma (komut satırı)

```bash
pip install -r requirements.txt
python src/veri_indir.py      # veriyi indir (data/ içinde hazır bir kopya da var)
python src/egit.py            # eğit + değerlendir (4 çekirdekli CPU'da ~2-3 dk, GPU gerekmez)
python src/tahmin_et.py       # en güncel veriyle tahmin

# Makro veri genişletmesi (ablasyon çalışması)
python src/makro_indir.py
python src/egit.py --set makro        # 23 öznitelik
python src/egit.py --set makro_fark   # seviyeler hariç, 20 öznitelik
python src/karsilastir.py
```

## Yöntem

**Hedef:** Fiyatın kendisi değil, log-getiri `y_h = ln(P[t+h] / P[t])` tahmin edilir. Fiyat seviyesi zamanla
çok değiştiği (430 $ → 5.300 $) için model, eğitimde görmediği seviyelere genelleme yapamaz. Getiri ise durağandır.
Tahmin sonra fiyata geri çevrilir: `P̂ = P[t] · exp(ŷ)`. Tek bir ağ, 4 ufku birlikte (çok-çıktılı) tahmin eder.

**Girdi:** Son 60 işlem gününe ait 12 öznitelik → `(12 × 60)` boyutlu matris.

**Veri bölmesi (kronolojik, karıştırma yok):**

| Küme | Dönem | Örnek |
|---|---|---|
| Eğitim | 2005-06 → 2020-12 | 3.902 |
| Doğrulama (erken durdurma) | 2021-01 → 2022-12 | 493 |
| Test (model hiç görmez) | 2023-01 → 2026-12 | 986 |

**Veri sızıntısı önlemleri:** Ölçekleyici yalnızca eğitim verisiyle fit edilir; kümeler arasında 10 günlük boşluk
bırakılır; tüm öznitelikler sadece geçmiş bilgiyle hesaplanır; TCN'deki evrişimler nedenseldir.

**Modeller:**
- **Naif (rastgele yürüyüş):** "Gelecekteki fiyat = bugünkü fiyat". Finansta yenmesi en zor taban çizgisidir.
- **Drift:** Eğitimdeki ortalama getiri ("altın hep biraz yükselir").
- **Ridge regresyon:** Doğrusal model. Derin öğrenmeye gerçekten gerek olup olmadığını sınamak için.
- **CNN-1D:** 3 evrişim katmanı + BatchNorm + global ortalama havuzlama (~25 bin parametre).
- **TCN:** Genişleme katsayısı 1-2-4-8 olan artık bloklar, 61 günlük alıcı alan (~24 bin parametre).

Sinir ağları 5 farklı tohumla eğitilir ve tahminleri ortalanır (topluluk). AdamW, erken durdurma (sabır 15) kullanılır.

## Sonuçlar (test dönemi: 2023-01 → 2026-12)

| Ufuk | Model | MAE ($) | MAPE (%) | Yön doğr. (%) | Beceri vs Naif (%) | DM p | PT yön p |
|---|---|---|---|---|---|---|---|
| 1 gün | Naif | 30.78 | 0.92 | – | 0.00 | – | – |
| | Drift | 30.71 | 0.92 | 54.3 | 0.03 | 0.75 | – |
| | Ridge | 30.73 | 0.92 | 51.7 | 0.65 | 0.24 | 0.46 |
| | CNN-1D | 31.05 | 0.93 | 47.8 | -0.36 | 0.60 | 0.26 |
| | TCN | 31.06 | 0.92 | 51.1 | -1.17 | 0.39 | 0.25 |
| 3 gün | Naif | 53.92 | 1.61 | – | 0.00 | – | – |
| | Drift | 53.76 | 1.60 | 54.5 | 0.12 | 0.71 | – |
| | Ridge | 53.79 | 1.60 | 52.9 | 0.71 | 0.31 | 0.50 |
| | CNN-1D | 54.86 | 1.62 | 53.6 | -1.25 | 0.58 | **0.010** |
| | TCN | 56.19 | 1.65 | 51.5 | -5.23 | 0.25 | 0.58 |
| 7 gün | Naif | 83.01 | 2.48 | – | 0.00 | – | – |
| | Drift | 82.22 | 2.46 | 58.2 | 0.28 | 0.70 | – |
| | Ridge | 82.41 | 2.46 | 58.2 | 0.19 | 0.86 | 0.050 |
| | CNN-1D | 82.36 | **2.44** | 58.4 | -0.75 | 0.85 | **0.001** |
| | TCN | 86.86 | 2.54 | 56.6 | -7.11 | 0.47 | 0.30 |
| 10 gün | Naif | 97.08 | 2.91 | – | 0.00 | – | – |
| | Drift | 96.34 | 2.89 | 57.4 | 0.43 | 0.70 | – |
| | Ridge | 97.58 | 2.92 | 57.6 | -0.31 | 0.85 | 0.18 |
| | CNN-1D | 98.02 | **2.89** | **61.2** | -1.36 | 0.81 | **0.001** |
| | TCN | 103.11 | 3.02 | 57.6 | -9.17 | 0.48 | 0.11 |

*Beceri = 1 − RMSE_model / RMSE_naif. DM: Diebold-Mariano (H0: model ile naif eşit doğrulukta).
PT: Pesaran-Timmermann yön testi, örtüşmeyen örneklerle (H0: model yönü bilemiyor).
Tam tablo: `results/metrikler.csv`.*

### Yorum

1. **Fiyat büyüklüğü:** Hiçbir model naif tahmini istatistiksel olarak anlamlı biçimde geçemedi (tüm DM p > 0,05).
   Hatalar ufukla birlikte artıyor (MAPE: 1 günde %0,9 → 10 günde %2,9). Bu sonuç, finans literatüründeki
   **etkin piyasa hipotezi** ile uyumludur: Geçmiş fiyatlardan gelecekteki fiyat büyüklüğünü tahmin etmek çok zordur.
2. **Yön:** CNN-1D 3, 7 ve 10 günlük ufuklarda yönü istatistiksel olarak anlamlı biçimde tahmin etti
   (PT p ≤ 0,01). 10 günde %61,2 yön doğruluğu, "hep yükselir" diyen Drift modelinin %57,4'ünün üzerinde.
   Yani CNN, fiyatın **ne kadar** değişeceğini bilemese de **hangi yöne** gideceğine dair zayıf ama gerçek bir sinyal yakalıyor.
3. **Mimari:** Basit CNN-1D, daha karmaşık TCN'den daha iyi sonuç verdi. Gürültülü ve az veride
   (yaklaşık 4 bin örnek) model karmaşıklığı aşırı öğrenmeye (overfitting) yol açıyor. Öğrenme eğrileri de bunu gösteriyor.
4. **1 günlük ufuk:** Hiçbir modelde sinyal yok. Günlük hareketler gürültüye çok yakın.

### Sınırlılıklar
- Tek bir test dönemi (2023–2026, güçlü yükseliş + 2026 düzeltmesi) kullanıldı. Kayan pencereli (walk-forward) doğrulama ile sonuçlar sağlamlaştırılabilir.
- Birden fazla test yapıldığı için (çoklu karşılaştırma) p-değerleri dikkatle yorumlanmalıdır.
- Haber ve jeopolitik olaylar gibi fiyat dışı bilgiler modele dahil değildir.

## Makro veri genişletmesi (ablasyon çalışması)

Temel 12 özniteliğe 11 makroekonomik öznitelik eklendi. Amaç, "Makro veri eklemek tahmini iyileştiriyor mu?" sorusunu cevaplamaktı.

| Grup | Öznitelikler | Kaynak |
|---|---|---|
| Fed ve faizler | Fed politika faizi (seviye + 60 günlük değişim), 3 aylık bono faizi değişimi, 10 yıllık reel faiz (seviye + değişim), enflasyon beklentisi değişimi | FRED, Yahoo |
| Borsalar ve risk | VIX (log seviye + değişim), DAX, Nikkei 225, BIST 100 getirileri | Yahoo |

FRED serileri, yayın gecikmesi nedeniyle 1 işlem günü geciktirilerek kullanılır. Üç öznitelik seti karşılaştırıldı: **Temel (12)**, **Makro (23)** ve **Makro, yalnız değişim (20)**. Son set, eğitimde görülmemiş seviyelere çıkabilen Fed faizi, reel faiz ve VIX seviyelerini içermez.

**Bulgular** (`results/karsilastirma/`):

1. **Anlamlı iyileşme yok.** Makro modellerin temel modellere karşı Diebold-Mariano testinde tüm p-değerleri > 0,05 çıktı.
2. **Doğrulama ile test çelişiyor.** Doğrulama setinde (2021–22) en iyi varyant Makro CNN-1D'ydi: naife göre %1,4 daha iyi. Testte (2023–26) ise en kötüsü oldu: 10 günde beceri −12,3. Bu, makro ilişkilerin dönemden döneme değiştiğini (dağılım kayması) gösteriyor. 2021–22'de faizler sıfırdan yükselmeye başlıyordu, 2023–26'da uzun süre yüksek kaldı.
3. **TCN makro veriden fayda gördü.** 10 günlük beceri −9,2'den −2,2'ye çıktı, ancak bu iyileşme anlamlı değil (DM p = 0,34).
4. **Permütasyon önemi:** Modeller en çok altının kendi geçmişine (teknik öznitelikler) dayanıyor; bu grup karıştırılınca hata %2–6 artıyor. Fed ve faiz grubunun katkısı %1'in altında. CNN-1D'de "Borsalar ve VIX" grubu karıştırılınca test hatası %4,4 *azalıyor*: Model bu grupla 2005–2020'de bir ilişki öğrenmiş, fakat bu ilişki 2023–26'da geçerli değil.

**Sonuç:** Fed faizi ve borsa verileri, altının *uzun vadeli* seviyesini açıklamada önemlidir. Ancak 1–10 günlük getiriyi tahmin etmede, bu bilgiler fiyata zaten hızla yansıdığı için ek fayda sağlamamaktadır.

## Grafikler (`results/`)
- `1_veri_ve_bolmeler.png`: Altın fiyatı ve eğitim/doğrulama/test bölmesi
- `2_ogrenme_egrileri.png`: Eğitim ve doğrulama kaybı
- `3_test_tahminleri.png`: 4 ufuk için gerçek ve tahmin değerleri
- `4_yakin_plan_7gun.png`: Son 120 gün, 7 günlük tahmin
- `5_metrik_karsilastirma.png`: MAPE ve yön doğruluğu karşılaştırması
- `makro/`, `makro_fark/`: Makro deneylerin aynı grafikleri
- `karsilastirma/beceri_karsilastirma.png`: Üç öznitelik setinin naife göre becerisi
- `karsilastirma/oznitelik_onemi.png`: Permütasyon önemi (hangi veri grubu ne kadar kullanılıyor)

## Yapay zeka kullanımı

Bu projede yapay zeka asistanı **Claude** (Anthropic) kapsamlı biçimde kullanılmıştır. Kodun yazılması,
deneylerin çalıştırılması, hata ayıklama, sunum arayüzünün geliştirilmesi ve rapor taslağının hazırlanması
Claude ile birlikte yapılmıştır. Proje gereksinimleri, kapsam kararları ve çalışmanın yönlendirilmesi
öğrenciye aittir.

Depodaki commit geçmişi bu çalışma sürecini olduğu gibi göstermektedir. Tüm sonuçlar depodaki kodla
yeniden üretilebilir.

> Akademik çalışmadır, yatırım tavsiyesi değildir.
