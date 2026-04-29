import os
import shutil
import random
from pathlib import Path

# ─── CONFIG ───────────────────────────────────────────────────────────────────
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DEEPFAKE_DIR    = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\Deepfake image detection"
IMD2020_DIR     = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\IMD2020"
DEEPDETECT_DIR  = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\DeepDetect-2025"
OUTPUT_DIR      = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\final_dataset"

TRAIN_R = 0.70
VAL_R   = 0.15
TEST_R  = 0.15

# DeepDetect-2025 config
DEEPDETECT_PER_CLASS = 10000   # ← 10,000 per class for faster training
DEEPDETECT_TRAIN_R   = 0.85
DEEPDETECT_VAL_R     = 0.15

FAKE_KEYWORDS = {"fake", "forged", "tampered", "manipulated", "deepfake", "spliced", "altered"}
REAL_KEYWORDS = {"real", "authentic", "original", "genuine"}

warnings_list = []
skipped       = 0
# ──────────────────────────────────────────────────────────────────────────────


def is_valid_image(path: Path) -> bool:
    if path.suffix.lower() not in EXTENSIONS:
        return False
    if path.stat().st_size == 0:
        return False
    return True


def collect_images_recursive(folder: Path) -> list:
    if not folder.exists():
        warnings_list.append(f"[MISSING] {folder}")
        return []
    images = []
    for f in folder.rglob("*"):
        if f.is_file():
            try:
                if is_valid_image(f):
                    images.append(f)
            except Exception:
                pass
    return images


def split_data(items: list, train_r: float, val_r: float, seed: int):
    random.seed(seed)
    data  = list(set(str(i) for i in items))
    data  = [Path(p) for p in data]
    random.shuffle(data)
    n     = len(data)
    t_end = int(n * train_r)
    v_end = t_end + int(n * val_r)
    return data[:t_end], data[t_end:v_end], data[v_end:]


def copy_files(file_list: list, dest_dir: Path, prefix: str = ""):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(file_list):
        src  = Path(src)
        ext  = src.suffix.lower()
        name = f"{prefix}_{i:06d}{ext}"
        dst  = dest_dir / name
        try:
            shutil.copy2(src, dst)
        except Exception as e:
            warnings_list.append(f"[COPY ERROR] {src} -> {e}")


def make_output_dirs():
    for split in ["train", "val", "test"]:
        for cls in ["real", "fake"]:
            Path(OUTPUT_DIR, split, cls).mkdir(parents=True, exist_ok=True)


def collect_deepfake():
    global skipped
    real, fake = [], []
    base = Path(DEEPFAKE_DIR)

    if not base.exists():
        warnings_list.append(f"[MISSING] Deepfake: {base}")
        return real, fake

    real_dirs = [
        base / "train-20250112T065955Z-001" / "train" / "real",
        base / "test-20250112T065939Z-001"  / "test"  / "real",
    ]
    fake_dirs = [
        base / "train-20250112T065955Z-001" / "train" / "fake",
        base / "test-20250112T065939Z-001"  / "test"  / "fake",
        base / "Sample_fake_images",
    ]

    seen_real = set()
    for d in real_dirs:
        if not d.exists():
            continue
        imgs = collect_images_recursive(d)
        for img in imgs:
            key = str(img.resolve())
            if key not in seen_real:
                seen_real.add(key)
                real.append(img)
        print(f"      [Deepfake] Real from: {d.parent.name}/{d.name} -> {len(imgs)}")

    seen_fake = set()
    for d in fake_dirs:
        if not d.exists():
            continue
        imgs = collect_images_recursive(d)
        for img in imgs:
            key = str(img.resolve())
            if key not in seen_fake:
                seen_fake.add(key)
                fake.append(img)
        print(f"      [Deepfake] Fake from: {d.parent.name}/{d.name} -> {len(imgs)}")

    return real, fake


def collect_imd2020():
    base     = Path(IMD2020_DIR)
    real_dir = base / "Authentic"
    fake_dir = base / "img"
    real, fake = [], []

    if not base.exists():
        warnings_list.append(f"[MISSING] IMD2020: {base}")
        return real, fake

    for img in collect_images_recursive(real_dir):
        real.append(img)
    for img in collect_images_recursive(fake_dir):
        fake.append(img)

    return real, fake


def collect_deepdetect():
    """DeepDetect-2025 dataset — high-res AI-generated images."""
    base = Path(DEEPDETECT_DIR)
    if not base.exists():
        warnings_list.append(f"[MISSING] DeepDetect-2025: {base}")
        return [], [], [], [], [], []

    # Collect all images from train and test
    dd_train_real = collect_images_recursive(base / "train" / "real")
    dd_train_fake = collect_images_recursive(base / "train" / "fake")
    dd_test_real  = collect_images_recursive(base / "test"  / "real")
    dd_test_fake  = collect_images_recursive(base / "test"  / "fake")

    # ── LIMIT DeepDetect to DEEPDETECT_PER_CLASS ─────────────────────────────
    random.seed(SEED)

    def limit_and_split(items):
        data = list(set(str(i) for i in items))
        random.shuffle(data)
        data = [Path(p) for p in data[:DEEPDETECT_PER_CLASS]]  # Limit here
        cut  = int(len(data) * DEEPDETECT_TRAIN_R)
        return data[:cut], data[cut:]

    tr_real,  val_real = limit_and_split(dd_train_real)
    tr_fake,  val_fake = limit_and_split(dd_train_fake)

    # Apply limit on test set as well
    random.seed(SEED)
    te_real = [Path(p) for p in random.sample(
        [str(i) for i in dd_test_real],
        min(1500, len(dd_test_real))
    )]
    te_fake = [Path(p) for p in random.sample(
        [str(i) for i in dd_test_fake],
        min(1500, len(dd_test_fake))
    )]

    return tr_real, tr_fake, val_real, val_fake, te_real, te_fake


def main():
    print("\n" + "="*60)
    print("   IMAGE FORGERY DETECTION — DATASET PREPARATION")
    print("="*60)

    # -- Clear any existing final_dataset directory before rebuild ---------------
    output = Path(OUTPUT_DIR)
    if output.exists():
        print(f"\n  Cleaning old final_dataset...")
        shutil.rmtree(output)
        print(f"  Old dataset deleted ✓")

    make_output_dirs()

    print("\n[1/3] Collecting Deepfake dataset...")
    df_real, df_fake = collect_deepfake()
    print(f"      Real: {len(df_real)} | Fake: {len(df_fake)}")

    print("[2/3] Collecting IMD2020 dataset...")
    imd_real, imd_fake = collect_imd2020()
    print(f"      Real: {len(imd_real)} | Fake: {len(imd_fake)}")

    print(f"[3/3] Collecting DeepDetect-2025 dataset (limited to {DEEPDETECT_PER_CLASS}/class)...")
    (dd_tr_real, dd_tr_fake,
     dd_val_real, dd_val_fake,
     dd_te_real,  dd_te_fake) = collect_deepdetect()
    print(f"      Train Real: {len(dd_tr_real)} | Train Fake: {len(dd_tr_fake)}")
    print(f"      Val   Real: {len(dd_val_real)} | Val   Fake: {len(dd_val_fake)}")
    print(f"      Test  Real: {len(dd_te_real)}  | Test  Fake: {len(dd_te_fake)}")

    print("\n[4/4] Splitting and copying files...")

    merged_real = df_real + imd_real
    merged_fake = df_fake + imd_fake

    p_tr_real, p_val_real, p_te_real = split_data(merged_real, TRAIN_R, VAL_R, SEED)
    p_tr_fake, p_val_fake, p_te_fake = split_data(merged_fake, TRAIN_R, VAL_R, SEED)

    final = {
        ("train", "real"): p_tr_real  + dd_tr_real,
        ("train", "fake"): p_tr_fake  + dd_tr_fake,
        ("val",   "real"): p_val_real + dd_val_real,
        ("val",   "fake"): p_val_fake + dd_val_fake,
        ("test",  "real"): p_te_real  + dd_te_real,
        ("test",  "fake"): p_te_fake  + dd_te_fake,
    }

    for (split, cls), files in final.items():
        dest   = Path(OUTPUT_DIR) / split / cls
        prefix = f"{split}_{cls}"
        copy_files(files, dest, prefix=prefix)
        print(f"  Copied {len(files):>5} -> {split}/{cls}/")

    total_real = len(df_real) + len(imd_real) + len(dd_tr_real) + len(dd_val_real) + len(dd_te_real)
    total_fake = len(df_fake) + len(imd_fake) + len(dd_tr_fake) + len(dd_val_fake) + len(dd_te_fake)

    print("\n" + "="*60)
    print("                  FINAL SUMMARY")
    print("="*60)
    print(f"\n  SOURCE BREAKDOWN:")
    print(f"  {'Deepfake Real':<30} {len(df_real):>6}")
    print(f"  {'Deepfake Fake':<30} {len(df_fake):>6}")
    print(f"  {'IMD2020 Real':<30} {len(imd_real):>6}")
    print(f"  {'IMD2020 Fake':<30} {len(imd_fake):>6}")
    print(f"  {'DeepDetect-2025 Real':<30} {len(dd_tr_real)+len(dd_val_real)+len(dd_te_real):>6}")
    print(f"  {'DeepDetect-2025 Fake':<30} {len(dd_tr_fake)+len(dd_val_fake)+len(dd_te_fake):>6}")
    print(f"\n  TOTAL REAL : {total_real}")
    print(f"  TOTAL FAKE : {total_fake}")
    print(f"  GRAND TOTAL: {total_real + total_fake}")
    print(f"\n  SPLIT BREAKDOWN:")
    print(f"  {'Split':<10} {'Real':>8} {'Fake':>8} {'Total':>8}")
    print(f"  {'-'*36}")
    for split in ["train", "val", "test"]:
        r = len(final[(split, "real")])
        f = len(final[(split, "fake")])
        print(f"  {split:<10} {r:>8} {f:>8} {r+f:>8}")

    print(f"\n  OUTPUT: {OUTPUT_DIR}")
    print(f"  Skipped: {skipped}")

    if warnings_list:
        print(f"\n  WARNINGS ({len(warnings_list)}):")
        for w in warnings_list[:10]:
            print(f"    {w}")

    print("\n" + "="*60)
    print("  Dataset preparation COMPLETE!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()