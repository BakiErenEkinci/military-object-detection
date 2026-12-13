# 🛰️ Military Object Detection (YOLOv8)

YOLOv8 ile hava/yer görüntülerinde **12 sınıf** askeri nesneyi (tank, uçak, savaş gemisi, asker, silah, siper vb.) tespit eden proje. 3 kişilik ekip çalışmasıdır.

> 📌 Yol haritası: [docs/ROADMAP.md](docs/ROADMAP.md) · Katkı kuralları: [CONTRIBUTING.md](CONTRIBUTING.md)

## Ekip
| Rol | Üye | Alan |
|---|---|---|
| 🅰️ Veri Mühendisi | _TBD_ | `data/`, EDA, veri doğrulama |
| 🅱️ ML Mühendisi | _TBD_ | `configs/`, eğitim, değerlendirme, export |
| 🅲 Uygulama / Entegrasyon | _TBD_ | `app/`, CLI, CI, dokümantasyon |

## Proje Yapısı
```
military-object-detection/
├── app/                 # Streamlit arayüzü            (C)
├── configs/             # Eğitim konfigürasyonları     (B)
├── data/                # data.yaml (veri seti git'e girmez) (A)
├── docs/                # Yol haritası, raporlar
├── models/              # Ağırlıklar (git'e girmez, Releases'tan indirilir)
├── notebooks/           # EDA ve analiz notebook'ları  (A)
├── scripts/             # train / val / detect / export / data_* betikleri
├── src/mod/             # Ortak Python paketi
└── tests/               # pytest testleri              (C)
```

## Kurulum (CUDA / GPU Destekli)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate

# 1) NVIDIA GPU (CUDA) için PyTorch'u önce kur (aksi halde Windows'ta CPU sürümü kurulabilir)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) Proje bağımlılıkları
pip install -r requirements.txt

# 3) CUDA ve Ultralytics doğrulaması
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
yolo checks
```

## Veri Seti
Kaggle — *Military Assets Dataset (12 Classes, YOLOv8 Format)*. İndirdikten sonra `data/train`, `data/val`, `data/test` altına yerleştirin (bkz. `data/data.yaml`).

## Durum
- [ ] Faz 0 — Kurulum
- [ ] Faz 1 — Veri ve iskelet
- [ ] Faz 2 — Baseline model
- [ ] Faz 3 — İyileştirme ve tam eğitim
- [ ] Faz 4 — Entegrasyon ve test
- [ ] Faz 5 — Teslim ve sunum

## Referans
Bu proje [Garvitkanani/Military-Object-Detection](https://github.com/Garvitkanani/Military-Object-Detection) çalışmasından esinlenerek yeniden geliştirilmektedir.
