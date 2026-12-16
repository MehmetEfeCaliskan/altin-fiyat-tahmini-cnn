"""
3. ADIM: MODELLER

İki CNN mimarisi + iki karşılaştırma (baseline) modeli:

  1) Naif (Rastgele Yürüyüş): "Yarınki fiyat = bugünkü fiyat."
     Finansta yenmesi en zor taban çizgisidir. Bir model bunu yenemiyorsa işe yaramaz.
  2) Ridge Regresyon: Son 20 günün özniteliklerinden doğrusal tahmin.
     "Derin öğrenmeye gerçekten gerek var mı?" sorusunun cevabı için.
  3) CNN-1D: Klasik 1 boyutlu evrişimli ağ. Filtreler zaman ekseninde kayarak
     kısa vadeli örüntüleri (ani düşüş, momentum vb.) yakalar.
  4) TCN (Temporal Convolutional Network): Genişletilmiş (dilated) ve nedensel (causal)
     evrişimler + artık (residual) bağlantılar. Genişleme 1,2,4,8 ile alıcı alan
     katlanarak büyür -> az parametreyle uzun geçmişi görür. Nedensel olduğu için
     her çıktı yalnızca geçmişe bakar. (Bai, Kolter, Koltun, 2018)

Tüm sinir ağları 4 çıktı üretir: 1, 3, 7 ve 10 gün sonrası için getiri (çok-çıktılı).
"""
import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, n_oz: int, n_cikti: int = 4, kanal: int = 32, birakma: float = 0.3):
        super().__init__()
        self.govde = nn.Sequential(
            nn.Conv1d(n_oz, kanal, kernel_size=5, padding=2),
            nn.BatchNorm1d(kanal), nn.ReLU(),
            nn.Conv1d(kanal, kanal * 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(kanal * 2), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(kanal * 2, kanal * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(kanal * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),           # zaman ekseninde global ortalama
        )
        self.bas = nn.Sequential(nn.Flatten(), nn.Dropout(birakma), nn.Linear(kanal * 2, n_cikti))

    def forward(self, x):                      # x: (batch, öznitelik, zaman)
        return self.bas(self.govde(x))


class NedenselKonv(nn.Module):
    """Sadece sol tarafa dolgu yapan evrişim: t anındaki çıktı t+1, t+2... görmez."""

    def __init__(self, giris, cikis, k, genisleme):
        super().__init__()
        self.sol_dolgu = (k - 1) * genisleme
        self.konv = nn.Conv1d(giris, cikis, k, dilation=genisleme)

    def forward(self, x):
        return self.konv(nn.functional.pad(x, (self.sol_dolgu, 0)))


class TCNBlok(nn.Module):
    def __init__(self, giris, cikis, k, genisleme, birakma):
        super().__init__()
        self.ag = nn.Sequential(
            NedenselKonv(giris, cikis, k, genisleme), nn.BatchNorm1d(cikis), nn.ReLU(), nn.Dropout(birakma),
            NedenselKonv(cikis, cikis, k, genisleme), nn.BatchNorm1d(cikis), nn.ReLU(), nn.Dropout(birakma),
        )
        self.kisayol = nn.Conv1d(giris, cikis, 1) if giris != cikis else nn.Identity()

    def forward(self, x):
        return torch.relu(self.ag(x) + self.kisayol(x))   # artık (residual) bağlantı


class TCN(nn.Module):
    def __init__(self, n_oz: int, n_cikti: int = 4, kanal: int = 32, k: int = 3, birakma: float = 0.2):
        super().__init__()
        bloklar, giris = [], n_oz
        for g in [1, 2, 4, 8]:                 # alıcı alan = 1 + 2*(3-1)*(1+2+4+8) = 61 gün
            bloklar.append(TCNBlok(giris, kanal, k, g, birakma))
            giris = kanal
        self.ag = nn.Sequential(*bloklar)
        self.bas = nn.Linear(kanal, n_cikti)

    def forward(self, x):
        return self.bas(self.ag(x)[:, :, -1])  # son zaman adımının temsili -> tahmin


def model_olustur(ad: str, n_oz: int) -> nn.Module:
    return {"CNN-1D": CNN1D, "TCN": TCN}[ad](n_oz)


def parametre_sayisi(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
