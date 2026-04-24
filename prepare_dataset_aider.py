"""
AIDER veri seti hazirlama scripti - 5 sinif

Sinif eslestirmesi:
  no_damage          <- normal          (alt ornekleme: MAX_NO_DAMAGE)
  flooded            <- flooded_areas
  fire               <- fire
  collapsed_building <- collapsed_building
  traffic_incident   <- traffic_incident

Kullanim:
    python prepare_dataset_aider.py

Script ne yapar:
    1. data/train/ ve data/val/ klasorlerini temizler
    2. AIDER klasorunden goruntuleri eslestirerek kopyalar
    3. Her sinifi %80 train / %20 val olarak boler
"""

import os
import sys
import shutil
import random
from pathlib import Path

BASE_DIR  = Path(__file__).parent
AIDER_DIR = BASE_DIR / "AIDER"
DATA_DIR  = BASE_DIR / "data"

CLASS_MAP = {
    "no_damage":          ["normal"],
    "flooded":            ["flooded_areas"],
    "fire":               ["fire"],
    "collapsed_building": ["collapsed_building"],
    "traffic_incident":   ["traffic_incident"],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_RATIO      = 0.80
MAX_NO_DAMAGE    = 550    # diger siniflara denk tutmak icin ust sinir
SEED             = 42


def collect_images(folders):
    imgs = []
    for folder_name in folders:
        folder = AIDER_DIR / folder_name
        if folder.is_dir():
            found = [f for f in folder.iterdir()
                     if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
            imgs.extend(found)
            print(f"  [+] {folder_name}: {len(found)} goruntu")
        else:
            print(f"  [!] Klasor bulunamadi: {folder_name}")
    return imgs


def copy_images(images, dest_dir, prefix=""):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in images:
        dst = dest_dir / src.name
        if dst.exists():
            stem, ext = src.stem, src.suffix
            counter = 1
            while dst.exists():
                dst = dest_dir / f"{stem}_{prefix}{counter}{ext}"
                counter += 1
        shutil.copy2(src, dst)


def clean_data_dir():
    """data/train ve data/val altini tamamen temizle."""
    for split in ["train", "val"]:
        split_dir = DATA_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
    print("[INFO] Eski data/ klasoru temizlendi.\n")


def main():
    random.seed(SEED)

    if not AIDER_DIR.exists():
        print(f"HATA: AIDER klasoru bulunamadi: {AIDER_DIR}")
        sys.exit(1)

    clean_data_dir()

    print("="*55)
    print("AIDER veri seti isleniyor...")
    print("="*55)

    summary = {}

    for cls_name, folders in CLASS_MAP.items():
        print(f"\n[{cls_name}]")
        imgs = collect_images(folders)

        # no_damage sinifini dengele
        if cls_name == "no_damage" and len(imgs) > MAX_NO_DAMAGE:
            random.shuffle(imgs)
            imgs = imgs[:MAX_NO_DAMAGE]
            print(f"  => Alt ornekleme: {MAX_NO_DAMAGE} goruntu secildi")

        random.shuffle(imgs)
        split_idx  = int(len(imgs) * TRAIN_RATIO)
        train_imgs = imgs[:split_idx]
        val_imgs   = imgs[split_idx:]

        copy_images(train_imgs, DATA_DIR / "train" / cls_name, prefix="tr_")
        copy_images(val_imgs,   DATA_DIR / "val"   / cls_name, prefix="vl_")

        summary[cls_name] = (len(train_imgs), len(val_imgs))
        print(f"  => {len(train_imgs)} train, {len(val_imgs)} val")

    # --- Ozet ---
    print("\n" + "="*55)
    print("HAZIRLIK TAMAMLANDI")
    print("="*55)
    print(f"\n{'Sinif':<15} {'Train':>8} {'Val':>8} {'Toplam':>8}")
    print("-"*41)
    total_t = total_v = 0
    for cls, (t, v) in summary.items():
        total_t += t
        total_v += v
        print(f"{cls:<15} {t:>8} {v:>8} {t+v:>8}")
    print("-"*41)
    print(f"{'TOPLAM':<15} {total_t:>8} {total_v:>8} {total_t+total_v:>8}")
    print(f"\nVeriler su klasore kaydedildi: {DATA_DIR}")
    print("Simdi egitimi balatabilirsiniz:  python src/train.py")


if __name__ == "__main__":
    main()
