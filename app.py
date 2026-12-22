"""
GoldForecast-CNN — sunum arayüzü: tarayıcıda açılan canlı altın fiyatı tahmini.

Çalıştırma (Windows):  baslat.bat dosyasına çift tıklayın
Elle çalıştırma:       streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))

from egit import klasorler  # noqa: E402
from tahmin_et import tahmin_uret, veri_getir  # noqa: E402

ALTIN = "#B8860B"
SET_ETIKET = {
    "temel": "Temel (12 öznitelik)",
    "makro": "Makro (23 öznitelik)",
    "makro_fark": "Makro, yalnız değişim (20)",
}

st.set_page_config(page_title="GoldForecast-CNN", page_icon="📈", layout="wide")


@st.cache_data(ttl=3600, show_spinner=False)
def veriyi_cek(oz_seti: str, yerel: bool):
    return veri_getir(oz_seti, yerel)


def veri_al(oz_seti: str, yerel: bool):
    """Canlı indirme başarısız olursa (ör. okul ağı engellerse) depodaki veriye düşer."""
    if yerel:
        return *veriyi_cek(oz_seti, True), "Depodaki veri"
    try:
        return *veriyi_cek(oz_seti, False), "Canlı (Yahoo Finance" + (" + FRED)" if oz_seti != "temel" else ")")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Canlı veri indirilemedi, depodaki veri kullanılıyor. Sebep: {e}. "
                   "Birkaç dakika sonra soldaki 'Veriyi yenile' ile tekrar deneyebilirsiniz.")
        return *veriyi_cek(oz_seti, True), "Depodaki veri (canlı indirme başarısız)"


def tl(sayi: float) -> str:
    """1234.5 -> '1.234,50' (Türkçe sayı biçimi)"""
    return f"{sayi:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------- Kenar çubuğu ----------------
with st.sidebar:
    st.header("Ayarlar")
    model_ad = st.radio("Model", ["CNN-1D", "TCN"], help="CNN-1D test döneminde daha iyi sonuç verdi.")
    oz_seti = st.selectbox("Öznitelik seti", list(SET_ETIKET), format_func=SET_ETIKET.get,
                           help="Temel: altın, gümüş, dolar, faiz, petrol, S&P 500. "
                                "Makro: + Fed faizi, reel faiz, enflasyon beklentisi, VIX, DAX, Nikkei, BIST 100.")
    kaynak = st.radio("Veri kaynağı", ["Canlı (internetten)", "Depodaki veri (çevrimdışı)"])
    if st.button("Veriyi yenile", width="stretch"):
        veriyi_cek.clear()
    st.divider()
    st.caption("GoldForecast-CNN · Bitirme projesi · Yazılım Mühendisliği\n\nAkademik çalışmadır, yatırım tavsiyesi değildir.")

st.title("GoldForecast-CNN")
st.markdown("#### Zaman Serisi Verileriyle Derin Öğrenme Tabanlı Altın Fiyatı Tahmin Modeli")
st.caption("Ons altın (USD) için 1, 3, 7 ve 10 işlem günü sonrası tahmin · 5 modelli topluluk ortalaması")

sekme_tahmin, sekme_test, sekme_makro, sekme_hakkinda = st.tabs(
    ["Canlı tahmin", "Test sonuçları", "Makro veri deneyi", "Proje hakkında"])

# ---------------- 1. Canlı tahmin ----------------
with sekme_tahmin:
    with st.spinner("Veri alınıyor ve model çalıştırılıyor..."):
        veri, makro, kaynak_adi = veri_al(oz_seti, kaynak.startswith("Depo"))
        t = tahmin_uret(veri, makro, model_ad, oz_seti)

    if oz_seti != "temel":
        st.info("Not: Makro setler test döneminde (2023–2026) temel setten daha iyi sonuç vermedi. "
                "Ayrıntı için 'Makro veri deneyi' sekmesine bakın.")

    kolonlar = st.columns(5)
    kolonlar[0].metric(f"Son fiyat · {t['tarih']:%d.%m.%Y}", f"{tl(t['bugun'])} $")
    for kol, u in zip(kolonlar[1:], t["ufuklar"]):
        kol.metric(f"{u['gun']} gün sonra", f"{tl(u['fiyat'])} $", f"{u['degisim_yuzde']:+.2f}%".replace(".", ","))

    # Grafik: son 60 işlem günü + tahminler (5 modelin en düşük-en yüksek yayılımıyla)
    gecmis = veri["altin"].iloc[-60:]
    gelecek_gunler = pd.bdate_range(t["tarih"] + pd.Timedelta(days=1), periods=max(u["gun"] for u in t["ufuklar"]))
    tarihler = [gelecek_gunler[u["gun"] - 1] for u in t["ufuklar"]]
    fiyatlar = [u["fiyat"] for u in t["ufuklar"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gecmis.index, y=gecmis.values, name="Gerçek fiyat",
                             line=dict(color=ALTIN, width=2),
                             hovertemplate="%{x|%d.%m.%Y}<br>%{y:,.2f} $<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[t["tarih"], *tarihler], y=[t["bugun"], *fiyatlar], name=f"Tahmin ({model_ad})",
        mode="lines+markers", line=dict(color="#1f5fbf", width=2, dash="dash"), marker=dict(size=9),
        error_y=dict(type="data", symmetric=False, color="#1f5fbf", thickness=1.2, width=6,
                     array=[0] + [u["ust"] - u["fiyat"] for u in t["ufuklar"]],
                     arrayminus=[0] + [u["fiyat"] - u["alt"] for u in t["ufuklar"]]),
        customdata=[["bugün"]] + [[f"{u['gun']} gün"] for u in t["ufuklar"]],
        hovertemplate="%{customdata[0]} · %{x|%d.%m.%Y}<br>%{y:,.2f} $<extra></extra>"))
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      title="Son 60 işlem günü ve gelecek 10 iş günü tahmini",
                      yaxis_title="USD / ons", legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Veri: {kaynak_adi} · Dikey çizgiler: topluluktaki 5 modelin en düşük ve en yüksek tahmini "
               "(istatistiksel güven aralığı değildir) · Tarihler iş günü olarak yaklaşıktır.")

    with st.expander("Bu tahmin ne kadar güvenilir?"):
        st.markdown(
            "- Test döneminde (2023–2026) hiçbir model, **\"fiyat değişmez\" diyen naif tahminden** "
            "istatistiksel olarak daha düşük hata vermedi. Ortalama hata 1 günde %0,9, 10 günde %2,9.\n"
            "- Buna karşılık **CNN-1D, fiyatın yönünü** 3, 7 ve 10 günlük ufuklarda anlamlı biçimde tahmin etti "
            "(10 günde %61,2 doğruluk; \"hep yükselir\" tahmini %57,4).\n"
            "- Yani tahmindeki **dolar miktarından çok yönüne** bakmak daha anlamlıdır.")

# ---------------- 2. Test sonuçları ----------------
with sekme_test:
    sonuc_dir = klasorler(oz_seti)[0]
    st.subheader(f"Test dönemi başarımı · {SET_ETIKET[oz_seti]}")
    st.caption("Modeller 2005–2020 ile eğitildi, 2021–2022 ile doğrulandı, 2023–2026'da hiç görmedikleri "
               "veriyle test edildi (986 gün).")
    tablo = pd.read_csv(sonuc_dir / "metrikler.csv")
    tablo = tablo.rename(columns={
        "Ufuk_gun": "Ufuk (gün)", "MAE": "MAE ($)", "RMSE": "RMSE ($)", "MAPE_%": "MAPE (%)",
        "Yon_Dogrulugu_%": "Yön doğruluğu (%)", "Beceri_vs_Naif_%": "Naife göre beceri (%)",
        "DM_p_degeri": "DM p", "PT_yon_p_degeri": "PT yön p"})
    ufuk = st.segmented_control("Ufuk", [1, 3, 7, 10], default=10, format_func=lambda h: f"{h} gün")
    secili = tablo[tablo["Ufuk (gün)"] == (ufuk or 10)].drop(columns="Ufuk (gün)")
    bicim = {c: "{:.2f}" for c in ["MAE ($)", "RMSE ($)", "MAPE (%)", "Yön doğruluğu (%)",
                                   "Naife göre beceri (%)"]} | {"DM p": "{:.3f}", "PT yön p": "{:.3f}"}
    for c, b in bicim.items():
        secili[c] = secili[c].map(lambda v, b=b: "–" if pd.isna(v) else b.format(v))
    st.dataframe(secili, hide_index=True, width="stretch")
    st.caption("Beceri > 0: naif tahminden daha iyi · DM p < 0,05: naiften fark anlamlı · "
               "PT p < 0,05: yön tahmini şanstan iyi")
    st.image(str(sonuc_dir / "3_test_tahminleri.png"), caption="Test dönemi: gerçek ve tahmin")
    sol, sag = st.columns(2)
    sol.image(str(sonuc_dir / "5_metrik_karsilastirma.png"), caption="MAPE ve yön doğruluğu")
    sag.image(str(sonuc_dir / "2_ogrenme_egrileri.png"), caption="Öğrenme eğrileri")

# ---------------- 3. Makro veri deneyi ----------------
with sekme_makro:
    st.subheader("Fed faizi ve borsa verileri tahmini iyileştirdi mi?")
    st.markdown(
        "Temel özniteliklere 11 makroekonomik öznitelik eklendi: **Fed politika faizi, 10 yıllık reel faiz, "
        "enflasyon beklentisi, 3 aylık bono faizi, VIX, DAX, Nikkei 225 ve BIST 100**. Aynı modeller üç "
        "öznitelik setiyle eğitilip karşılaştırıldı.\n\n"
        "**Sonuç:** Makro veri hiçbir modelde anlamlı iyileşme sağlamadı (tüm Diebold-Mariano p > 0,05). "
        "Modeller en çok altının kendi fiyat geçmişine dayanıyor; Fed ve faiz grubunun katkısı %0,3'ün altında. "
        "Fed kararları piyasa tarafından önceden fiyatlandığı için kısa vadeli tahmine ek bilgi katmıyor.")
    kd = KOK / "results" / "karsilastirma"
    st.image(str(kd / "beceri_karsilastirma.png"), caption="Üç öznitelik setinin naife göre becerisi")
    st.image(str(kd / "oznitelik_onemi.png"),
             caption="Permütasyon önemi: bir grup karıştırılınca hata ne kadar artıyor?")

# ---------------- 4. Proje hakkında ----------------
with sekme_hakkinda:
    st.subheader("Proje akışı")
    st.markdown(
        "1. **Veri:** Yahoo Finance'ten 2005–2026 arası günlük altın, gümüş, dolar endeksi, 10 yıllık faiz, "
        "petrol ve S&P 500 (5.519 işlem günü).\n"
        "2. **Öznitelikler:** Getiriler, trend, oynaklık, RSI gibi 12 öznitelik.\n"
        "3. **Pencereleme:** Son 60 günün öznitelikleri → 12 × 60 boyutlu girdi.\n"
        "4. **Hedef:** Fiyat değil, log-getiri tahmin edilir; sonra fiyata çevrilir.\n"
        "5. **Modeller:** CNN-1D ve TCN (genişletilmiş nedensel evrişim), her biri 5 farklı tohumla eğitilip "
        "ortalaması alınır. Karşılaştırma için Naif, Drift ve Ridge regresyon.\n"
        "6. **Değerlendirme:** MAE, RMSE, MAPE, yön doğruluğu; Diebold-Mariano ve Pesaran-Timmermann testleri.\n\n"
        "Tüm deney normal bir dizüstü bilgisayarda yaklaşık 2–3 dakikada çalışır, ekran kartı gerekmez.")
    st.image(str(KOK / "results" / "1_veri_ve_bolmeler.png"), caption="Altın fiyatı ve veri bölmesi")
