# Post-Disaster Building Damage Classification Using Deep Learning

ResNet18 transfer learning ile afet sonrasi bina goruntuleri uzerinde 4 sinifli hasar siniflandirmasi.

## Siniflar

| Sinif | Aciklama |
|-------|----------|
| `no_damage` | Hasar yok |
| `minor_damage` | Kucuk hasar |
| `major_damage` | Buyuk hasar |
| `destroyed` | Yikilmis |

## Proje Yapisi

```
├── data/
│   ├── train/          # Egitim verileri (4 sinif klasoru)
│   └── val/            # Dogrulama verileri (4 sinif klasoru)
├── models/             # Kaydedilen model (best_model.pth)
├── results/            # Grafikler ve metrik ciktilari
├── src/
│   ├── config.py       # Hiperparametreler ve yol ayarlari
│   ├── dataset.py      # Veri yukleme ve augmentation
│   ├── model.py        # ResNet18 model tanimi
│   ├── train.py        # Egitim dongusu
│   ├── evaluate.py     # Degerlendirme ve gorsellestirme
│   └── predict.py      # Tekil goruntu tahmini
├── web/
│   └── app.py          # Gradio web arayuzu
├── notebooks/
│   └── exploration.ipynb
└── requirements.txt
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Veri Seti

Kaggle'dan **"Damaged Buildings Dataset"** indirin:
```bash
kaggle datasets download -d mehrael/damaged-buildings-dataset
```

Indirilen dosyalari asagidaki klasor yapisina gore yerleştirin:
```
data/
├── train/
│   ├── no_damage/       # egitim goruntuleri
│   ├── minor_damage/
│   ├── major_damage/
│   └── destroyed/
└── val/
    ├── no_damage/       # dogrulama goruntuleri
    ├── minor_damage/
    ├── major_damage/
    └── destroyed/
```

## Kullanim

### 1. Egitim

```bash
python src/train.py
```

Egitim tamamlandiginda:
- En iyi model `models/best_model.pth` olarak kaydedilir
- Egitim gecmisi `results/history.pt` olarak kaydedilir

### 2. Degerlendirme

```bash
python src/evaluate.py
```

`results/` klasorune asagidaki dosyalar kaydedilir:
- `confusion_matrix.png` — 4x4 karisiklik matrisi
- `training_curves.png` — Loss ve accuracy grafikleri
- `classification_report.txt` — Precision, Recall, F1-score
- `sample_predictions.png` — Ornek tahminler

### 3. Tekil Goruntu Tahmini (CLI)

```bash
python src/predict.py path/to/image.jpg
```

Sonucu kaydetmek icin:
```bash
python src/predict.py path/to/image.jpg --save results/my_prediction.png
```

### 4. Web Arayuzu (Sunum Icin)

```bash
python web/app.py
```

Tarayici otomatik acilir: `http://localhost:7860`

Dis erisim icin `web/app.py` dosyasinda `share=True` yapabilirsiniz.

### 5. Notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

## Model Detaylari

- **Model:** ResNet18 (ImageNet pretrained)
- **Son katman:** `Dropout(0.5)` + `Linear(512, 4)`
- **Loss:** CrossEntropyLoss
- **Optimizer:** Adam (lr=0.0001)
- **Scheduler:** ReduceLROnPlateau (patience=3, factor=0.1)
- **Early Stopping:** patience=5

## Degerlendirme Metrikleri

- Accuracy
- Precision / Recall / F1-Score (sinif bazli)
- Confusion Matrix (sayisal ve normalize)

## Teknolojiler

- Python 3.8+
- PyTorch & Torchvision
- scikit-learn
- Matplotlib & Seaborn
- Gradio
- NumPy, Pillow, tqdm
