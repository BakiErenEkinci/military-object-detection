# 🗺️ Yol Haritası — Military Object Detection (YOLOv8)

> Referans proje: [Garvitkanani/Military-Object-Detection](https://github.com/Garvitkanani/Military-Object-Detection)
> Hedef: Aynı sistemi (12 sınıflı askeri nesne tespiti, YOLOv8, Streamlit demo) 3 kişilik ekip olarak, referanstaki hataları düzelterek **faz faz** yeniden inşa etmek.

## 1. Referans Projenin Analizi

| Bileşen | Referansta ne var | Tespit edilen sorun / iyileştirme |
|---|---|---|
| `data/data.yaml` | 12 sınıf, Kaggle "Military Assets Dataset (12 Classes, YOLOv8 Format)" | Mutlak Windows yolları (`C:\...`) → **göreli yol** kullanılmalı |
| `scripts/train.py` | YOLOv8m, 100 epoch, imgsz 640, batch 8, AdamW, patience 25 | Parametreler kod içine gömülü → **config dosyası + argparse** |
| `scripts/val.py` | — | Aslında `predict` çalıştırıyor (detect.py'nin kopyası) → **`model.val()`** olmalı |
| `scripts/detect.py` | Klasördeki resimlere çıkarım | Kaynak yolu sabit, `device=0` zorunlu → **CLI argümanları, CPU fallback** |
| `scripts/export.py` | ONNX export | Format/opset parametresiz |
| `scripts/app.py` | Streamlit: resim yükle → tespit → indir | Tekrarlı importlar, model her etkileşimde yeniden yükleniyor → **`st.cache_resource`**, conf slider, video desteği |
| `models/*.pt` | best/last/yolov8m (her biri ~52 MB) repoda | Ağırlıklar git'e konmamalı → **GitHub Releases / Git LFS** |
| Sonuçlar | mAP50 ≈ %52–55, mAP50-95 ≈ %35, val cls_loss ≈ 12 (anormal yüksek) | Sınıf dengesizliği / etiket kalitesi analiz edilmeli |

**Sınıflar (12):** `camouflage_soldier, weapon, military_tank, military_truck, military_vehicle, civilian, soldier, civilian_vehicle, military_artillery, trench, military_aircraft, military_warship`

## 2. Ekip ve Sorumluluk Bölümü

| Rol | Kişi | Sahip olduğu klasörler | Ana sorumluluk |
|---|---|---|---|
| 🅰️ **Veri Mühendisi** (Data Lead) | Üye A | `data/`, `notebooks/eda*`, `scripts/data_*.py` | Veri seti indirme, doğrulama, EDA, sınıf dengesi, augmentation stratejisi, hata analizi |
| 🅱️ **ML Mühendisi** (Model Lead) | Üye B | `configs/`, `scripts/train.py`, `scripts/val.py`, `scripts/export.py` | Eğitim pipeline'ı, deneyler, hiperparametre, değerlendirme, export |
| 🅲 **Uygulama / Entegrasyon** (App & DevOps Lead) | Üye C | `app/`, `scripts/detect.py`, `.github/`, `README.md` | CLI çıkarım, Streamlit arayüz, CI, model dağıtımı (Releases), dokümantasyon |

> Proje yöneticiliği (issue/milestone takibi, haftalık toplantı) dönüşümlü yapılır: her fazın "Faz Sorumlusu" aşağıda belirtilmiştir.

### Arayüz Sözleşmeleri (paralel çalışmayı mümkün kılar)
1. **A → B:** `data/data.yaml` göreli yollarla, `data/{train,val,test}/{images,labels}` yapısı. A, Faz 1 sonunda `scripts/data_check.py` çıktısını "temiz" olarak teslim eder.
2. **B → C:** Model `models/best.pt` adıyla, GitHub Release üzerinden (`vX.Y-model`) yayınlanır. Sınıf isimleri modelin içinden (`model.names`) okunur — C hiçbir sınıf listesini elle yazmaz.
3. **Ortak:** `src/mod/` paketindeki `load_model(path, device)` ve `predict(model, source, conf)` fonksiyon imzaları Faz 0'da sabitlenir; C ve B bu imzalara göre çalışır.

## 3. Fazlar

```mermaid
flowchart LR
  F0["Faz 0 - Kurulum"] --> F1["Faz 1 - Veri ve İskelet"]
  F1 --> F2["Faz 2 - Baseline Model"]
  F2 --> F3["Faz 3 - İyileştirme ve Tam Eğitim"]
  F3 --> F4["Faz 4 - Entegrasyon ve Test"]
  F4 --> F5["Faz 5 - Teslim ve Sunum"]
```

### Faz 0 — Kurulum ve Anlaşma (2–3 gün) · Faz Sorumlusu: C
| Kim | Görev | Çıktı |
|---|---|---|
| Hepsi | Repo'yu klonla, `venv` + CUDA destekli PyTorch + `requirements.txt` kur, `torch.cuda.is_available()` ve `yolo checks` doğrula | Herkes `yolov8n.pt` ile örnek resim tespit edebiliyor |
| Hepsi | `CONTRIBUTING.md` kurallarını oku, branch/commit kurallarında anlaş | — |
| A | Kaggle hesabı + API token, veri setinin boyutunu/lisansını ve train/val/test ayrımında sızıntı (data leakage) olup olmadığını kontrol et | Veri indirme talimatı |
| B | CUDA eğitim ortamını belgele (örn. RTX 4060 8 GB VRAM için `amp=True`, `batch=16`, Windows `workers` ayarı, sabit `seed=42`) | `docs/compute.md` |
| C | Branch koruma (`main`), issue şablonları, CI iskeleti | Çalışan GitHub Actions (lint) |

✅ **Çıkış kriteri:** Herkesin ortamı (ve eğitim makinesinde CUDA) çalışıyor, roller ve arayüz sözleşmeleri onaylandı.

### Faz 1 — Veri Hazırlığı ve Kod İskeleti (1 hafta) · Faz Sorumlusu: A
| Kim | Görev | Çıktı |
|---|---|---|
| A | `scripts/data_download.py` (Kaggle API), göreli `data.yaml` | Veri seti indirilebilir |
| A | `scripts/data_check.py`: boş/bozuk etiket, sınır dışı kutu, eşleşmeyen resim-etiket kontrolü | Doğrulama raporu |
| A | `notebooks/eda.ipynb`: sınıf dağılımı, kutu boyutları, örnek görseller | EDA raporu (sınıf dengesizliği tablosu) |
| B | `configs/train_baseline.yaml` + `train.py` (argparse + config) | Küçük alt küme (ör. 200 resim) ile 3 epoch'luk "smoke test" |
| B | `val.py` düzeltmesi (`model.val()`, metrikleri CSV/JSON'a yaz) | Doğru çalışan değerlendirme |
| C | `scripts/detect.py`: `--source --weights --conf --device`, resim/klasör/video | CLI çalışıyor (önceden eğitilmiş `yolov8n.pt` ile) |
| C | `app/streamlit_app.py` iskeleti (`st.cache_resource`, conf slider) | Arayüz `yolov8n.pt` ile çalışıyor |

✅ **Çıkış kriteri:** Veri temiz, eğitim/değerlendirme/çıkarım uçtan uca küçük ölçekte çalışıyor.

### Faz 2 — Baseline Model ve Deney Altyapısı (1 hafta) · Faz Sorumlusu: B
| Kim | Görev | Çıktı |
|---|---|---|
| B | CUDA (`device=0`, `amp=True`, `seed=42`) ile YOLOv8n ve YOLOv8s baseline eğitimleri (30–50 epoch) | `experiments/` karşılaştırma tablosu: mAP50, mAP50-95, Precision, Recall, FPS, VRAM, süre |
| B | İlk modeli `v0.1-model` Release olarak yayınla | `best.pt` indirilebilir |
| A | Baseline confusion matrix ve sınıf bazlı AP üzerinden hata analizi (hangi sınıflar karışıyor, küçük nesne performansı?) | `docs/error_analysis_v1.md` |
| A | Augmentation / sınıf dengeleme hipotezleri (mosaic, copy-paste, HSV, sınıf ağırlığı / oversampling) | Hipotez listesi → B'ye |
| C | Release'ten model indiren yardımcı (`scripts/download_weights.py`), app'i gerçek modelle bağla | Demo gerçek modelle çalışıyor |

✅ **Çıkış kriteri:** Referans değerlerle karşılaştırılabilir, tekrar üretilebilir baseline (hedef: mAP50 ≥ %45) ve çalışan demo.

### Faz 3 — Ablasyon, İyileştirme ve Tam Eğitim (1,5–2 hafta) · Faz Sorumlusu: B
| Kim | Görev | Çıktı |
|---|---|---|
| B | YOLOv8m tam eğitim (CUDA + AMP, 100 epoch, AdamW, patience 25 — referans ayarları) | Referansla birebir karşılaştırma |
| B | Kontrollü ML deneyleri / ablasyon (tek değişken değiştirerek): augmentation, `imgsz` (640 vs 800), optimizer/lr, model ölçeği (v8n vs v8s vs v8m) | `experiments/results.md` (deney günlüğü + PR/F1/Loss grafikleri) |
| B | `export.py`: ONNX export, CUDA vs CPU çıkarım hızı (ms / FPS) karşılaştırması | `v1.0-model` Release (`best.pt` + `best.onnx`) |
| A | **Test seti** üzerinde (eğitimde hiç dokunulmamış) nihai sınıf bazlı değerlendirme ve yanlış tespit (FP/FN) galerisi | `docs/results.md` |
| C | App'e video/webcam desteği, tespit istatistikleri (sınıf sayımları), sonuç indirme | Gelişmiş demo |

✅ **Çıkış kriteri:** Referans mAP50 (%54,6) değerine ulaşılması veya geçilmesi; deney/ablasyon tablosu ve ONNX modeli.

### Faz 4 — Entegrasyon, Test ve Dokümantasyon (1 hafta) · Faz Sorumlusu: C
| Kim | Görev | Çıktı |
|---|---|---|
| C | `tests/` (pytest): detect CLI, model yükleme, app yardımcıları; CI'da çalıştır | Yeşil CI |
| C | Opsiyonel: Streamlit Community Cloud / Hugging Face Spaces deploy | Canlı demo linki |
| B | Eğitimi tekrar üretilebilir kılma (seed, config, komutlar README'de) | Reproducibility bölümü |
| A | Veri bölümü dokümantasyonu, lisans/atıf | README veri bölümü |
| Hepsi | Çapraz kod incelemesi (herkes başkasının modülünü test eder) | Kapanmış bug issue'ları |

✅ **Çıkış kriteri:** Temiz `main`, yeşil CI, tam README.

### Faz 5 — Teslim ve Sunum (3–4 gün) · Faz Sorumlusu: A
| Kim | Görev |
|---|---|
| A | Rapor: veri ve analiz bölümü |
| B | Rapor: model, deneyler, sonuçlar |
| C | Rapor: sistem mimarisi, demo videosu |
| Hepsi | Sunum provası, `v1.0` tag'i ve Release notları |

## 4. Koordinasyon Kuralları
- **Haftalık senkron toplantı** (30 dk): Ne bitti / ne yapılacak / engeller. Günlük kısa durum mesajı (grup sohbeti).
- **GitHub Projects (Kanban):** `Backlog → To Do → In Progress → Review → Done`. Her görev bir issue; her faz bir **Milestone**.
- **Branch:** `main` (korumalı) ← `feature/<faz>-<kısa-ad>` (örn. `feature/f1-data-check`). Doğrudan `main`'e push yok.
- **PR:** En az **1 onay** (sahibi olmayan bir üyeden). Faz sonunda faz sorumlusu milestone'u kapatır.
- **Büyük dosyalar:** Veri seti ve `.pt` ağırlıkları asla commit edilmez → Kaggle / GitHub Releases.

## 5. Zaman Çizelgesi (önerilen, ~6 hafta)

| Hafta | Faz | Teslim |
|---|---|---|
| 1 | Faz 0 + Faz 1 başlangıç | Ortamlar hazır |
| 2 | Faz 1 | Veri temiz, uçtan uca smoke test |
| 3 | Faz 2 | Baseline model + demo |
| 4–5 | Faz 3 | v1.0 model (pt + onnx) |
| 6 | Faz 4 + Faz 5 | CI, dokümantasyon, sunum |

## 6. Riskler

| Risk | Önlem |
|---|---|
| VRAM taşması (OOM) veya Windows DataLoader yavaşlığı | `amp=True` (FP16), `batch=16` (gerekirse `batch=8` + gradient accumulation), `workers=2–4` |
| Sınıf dengesizliği ve veri sızıntısı → yanıltıcı mAP | Faz 0/1'de split kontrolü, Faz 2 hata analizi, oversampling / augmentation |
| Ekip üyesinin gecikmesi diğerlerini bloklar | Arayüz sözleşmeleri + önceden eğitilmiş `yolov8n.pt` ile bağımsız geliştirme |
| Merge conflict | Klasör sahipliği (CODEOWNERS), küçük ve sık PR |
