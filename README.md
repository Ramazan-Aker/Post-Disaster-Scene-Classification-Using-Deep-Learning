# Post-Disaster Scene Classification Using Deep Learning

**[English](#english) · [Türkçe](#turkce)**

---

<a id="english"></a>
## English

ResNet18 transfer learning for **5-class** post-disaster / aerial scene classification. Training and evaluation use PyTorch; a Gradio web UI is included for demos.

### Classes

| Class code | Description |
|------------|-------------|
| `no_damage` | No damage (normal) |
| `flooded` | Flooded area |
| `fire` | Fire |
| `collapsed_building` | Collapsed building |
| `traffic_incident` | Traffic incident |

### Project layout

```
├── AIDER/                      # Raw data (local; not in repo — .gitignore)
│   ├── normal/
│   ├── flooded_areas/
│   ├── fire/
│   ├── collapsed_building/
│   └── traffic_incident/
├── data/
│   ├── train/                  # 5 class folders (created by script)
│   └── val/
├── models/                     # best_model.pth after training
├── results/                    # Metrics and plots
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py                # ResNet18 + classifier head
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── web/
│   └── app.py                  # Gradio UI
├── notebooks/
│   └── exploration.ipynb
├── prepare_dataset_aider.py   # AIDER → data/train, data/val (80/20)
├── requirements.txt
└── README.md
```

### Setup

```bash
pip install -r requirements.txt
```

Python 3.8+ is recommended. Install a suitable [PyTorch](https://pytorch.org/) build for GPU if available.

### Dataset (AIDER)

1. Place the raw AIDER folder layout under the project root as `AIDER/` (expected names: `normal`, `flooded_areas`, `fire`, `collapsed_building`, `traffic_incident`).
2. Run the preparation script. It builds `data/train` and `data/val` and may clear existing `data` content. The `no_damage` class is capped for balance (see `MAX_NO_DAMAGE` in the script).

```bash
python prepare_dataset_aider.py
```

3. Run training (below).

> **Note:** `AIDER/` is large and is excluded from this repository via `.gitignore`. After cloning, add the data locally, then run `prepare_dataset_aider.py`.

### Usage

**1. Training**

```bash
python src/train.py
```

- Best weights: `models/best_model.pth`
- History: `results/history.pt`

**2. Evaluation**

```bash
python src/evaluate.py
```

Sample outputs in `results/`: `confusion_matrix.png`, `training_curves.png`, `classification_report.txt`, `sample_predictions.png`.

**3. Single image (CLI)**

```bash
python src/predict.py path/to/image.jpg
```

```bash
python src/predict.py path/to/image.jpg --save results/my_prediction.png
```

**4. Web UI (Gradio)**

Requires a trained `models/best_model.pth`.

```bash
python web/app.py
```

Default: `http://localhost:7860` — for a public link, set `share=True` in `web/app.py`.

**5. Notebook**

```bash
pip install jupyter
jupyter notebook notebooks/exploration.ipynb
```

### Model & training settings

- **Backbone:** ResNet18 (ImageNet weights: `IMAGENET1K_V1`)
- **Head:** `Dropout(0.4)` + `Linear(512 → 5)`
- **Loss:** `CrossEntropyLoss`
- **Optimizer:** Adam, `lr = 0.0001`
- **Scheduler:** `ReduceLROnPlateau` (patience=3, factor=0.1)
- **Early stopping:** patience=5
- **Input:** 224×224; batch 32; seed 42

See `src/config.py` for all hyperparameters.

### Metrics

- Accuracy
- Per-class precision / recall / F1
- Confusion matrix (raw and normalized)

### Dependencies (summary)

PyTorch, torchvision, NumPy, Matplotlib, Seaborn, scikit-learn, Pillow, tqdm, OpenCV, Gradio.

*Developed for a computer vision / disaster–response imagery course or project context.*

---

<a id="turkce"></a>
## Türkçe

ResNet18 tabanlı transfer öğrenme ile havadan/afet sonrası görsellerde **5 sınıf** sahne sınıflandırması. Eğitim ve değerlendirme PyTorch; sunum için Gradio web arayüzü vardır.

### Sınıflar

| Sınıf (kod) | Açıklama |
|-------------|----------|
| `no_damage` | Hasar yok (normal) |
| `flooded` | Su baskını / su taşkınlığı alanı |
| `fire` | Yangın |
| `collapsed_building` | Yıkık / çökmüş yapı |
| `traffic_incident` | Trafik olayı |

### Proje yapısı

```
├── AIDER/                      # Ham veri (yerel; repoda yok, .gitignore)
│   ├── normal/
│   ├── flooded_areas/
│   ├── fire/
│   ├── collapsed_building/
│   └── traffic_incident/
├── data/
│   ├── train/                  # 5 sınıf klasörü (script ile oluşur)
│   └── val/
├── models/                     # Eğitimde kayıt: best_model.pth
├── results/                    # Metrikler ve grafikler
├── src/
│   ├── config.py               # Sınıf sayıları, yollar, hiperparametreler
│   ├── dataset.py
│   ├── model.py                # ResNet18 + sınıflandırıcı
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── web/
│   └── app.py                  # Gradio arayüz
├── notebooks/
│   └── exploration.ipynb
├── prepare_dataset_aider.py   # AIDER → data/train, data/val (80/20)
├── requirements.txt
└── README.md
```

### Kurulum

```bash
pip install -r requirements.txt
```

Python 3.8+ önerilir. GPU için uygun [PyTorch](https://pytorch.org/) kurulumunu tercih edin.

### Veri seti (AIDER)

1. AIDER ham klasörlerini proje köküne `AIDER/` altında toplayın (script’in beklediği isimler: `normal`, `flooded_areas`, `fire`, `collapsed_building`, `traffic_incident`).
2. Aşağıdaki komut `data/train` ve `data/val` yapısını üretir; gerekirse mevcut `data` altını temizler. `no_damage` sınıfında denge için üst sınır (script içinde `MAX_NO_DAMAGE`) uygulanır.

```bash
python prepare_dataset_aider.py
```

3. Eğitimi çalıştırın (aşağıda).

> **Not:** `AIDER/` büyük olduğu için bu depo `.gitignore` ile ham görüntüleri içermez. Repoyu klonladıysanız veriyi kendiniz yerleştirip `prepare_dataset_aider.py` çalıştırmalısınız.

### Kullanım

**1. Eğitim**

```bash
python src/train.py
```

- En iyi ağırlıklar: `models/best_model.pth`
- Eğitim geçmişi: `results/history.pt`

**2. Değerlendirme**

```bash
python src/evaluate.py
```

`results/` altına örnek çıktılar: `confusion_matrix.png`, `training_curves.png`, `classification_report.txt`, `sample_predictions.png`.

**3. Tek görüntü (CLI)**

```bash
python src/predict.py path/to/image.jpg
```

```bash
python src/predict.py path/to/image.jpg --save results/my_prediction.png
```

**4. Web arayüzü (Gradio)**

Önce eğitilmiş `models/best_model.pth` olmalı.

```bash
python web/app.py
```

Varsayılan: `http://localhost:7860` — dış paylaşım için `web/app.py` içinde `share=True` kullanılabilir.

**5. Notebook**

```bash
pip install jupyter
jupyter notebook notebooks/exploration.ipynb
```

### Model ve eğitim ayarları

- **Omurga:** ResNet18 (ImageNet ön eğitimli ağırlıklar: `IMAGENET1K_V1`)
- **Sınıflandırıcı:** `Dropout(0.4)` + `Linear(512 → 5)`
- **Kayıp:** `CrossEntropyLoss`
- **Optimizer:** Adam, `lr = 0.0001`
- **Scheduler:** `ReduceLROnPlateau` (patience=3, factor=0.1)
- **Early stopping:** patience=5
- **Girdi boyutu:** 224×224; batch 32; seed 42

Ayrıntılı sayılar: `src/config.py`.

### Metrikler

- Doğruluk (accuracy)
- Sınıf bazlı precision / recall / F1
- Karışıklık matrisi (ham ve normalize)

### Bağımlılıklar (özet)

PyTorch, torchvision, NumPy, Matplotlib, Seaborn, scikit-learn, Pillow, tqdm, OpenCV, Gradio.

*Afet / acil durum görselleri üzerinde bilgisayarlı görü dersi veya proje kapsamında geliştirilmiştir.*
