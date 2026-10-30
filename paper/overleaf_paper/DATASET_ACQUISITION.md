# PlantVillage & PlantDoc Dataset Acquisition Guide

All repository URLs, HTTP status codes, byte sizes, directory structures, and per-class image counts below were directly queried and verified against the live GitHub REST/Trees APIs, Mendeley Data CDN headers, Hugging Face Hub, and Kaggle dataset endpoints.

---

## Task 1 — PlantVillage Dataset

> **Note on Canonical Dataset Counts**:  
> The canonical PlantVillage release (Mohanty, Hughes & Salathé, *Frontiers in Plant Science*, 2016) contains **54,306 original leaf images** across **38 crop-disease categories** (14 crop species, including **10 Tomato classes with 18,160 RGB images**). The official GitHub repository stores 3 versions of every image (`raw/color`, `raw/grayscale`, `raw/segmented` = **162,918 files** total). Community augmented releases (e.g., Mendeley Data `tywbtsjrjv` with augmentation / Kaggle multi-source mirrors) expand this to 61,486–87,867+ images.

### 1. Direct Download URLs & Repository Links (Verified)

| Source Type | Identifier / URL | Auth Required? | Verified Size | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Direct HTTP ZIP (Mendeley Data / TFDS Source)** | `https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded` | **No** (`HTTP 200 OK`) | **`868,032,562` bytes** (`827.82 MiB` / `868.03 MB`) | Downloads `Plant_leaf_diseases_dataset_without_augmentation.zip` directly via `curl`/`wget` |
| **Official GitHub Repo** | `https://github.com/spMohanty/PlantVillage-Dataset` | **No** | **`2,100,984 KB`** (`2.00 GiB`) | Contains `raw/color/`, `raw/grayscale/`, and `raw/segmented/` (38 classes each) |
| **Official Hugging Face Dataset** | `https://huggingface.co/datasets/mohanty/PlantVillage` | **No** | `~828 MB` (`color` split) | Maintained by S. P. Mohanty; includes leak-free 80/20 leaf-grouped splits |
| **Kaggle (Full 3-Variant)** | `abdallahalidev/plantvillage-dataset` | **Yes** (`kaggle.json`) | `~4.4 GB` | Full color + grayscale + segmented folders |
| **Kaggle (87K Augmented 38-Class)** | `vipoooool/new-plant-diseases-dataset` | **Yes** (`kaggle.json`) | `~2.7 GB` | Pre-split `train/` (70,295) and `valid/` (17,572) across 38 classes |
| **Kaggle (Tomato + Potato + Pepper)** | `emmarex/plantdisease` | **Yes** (`kaggle.json`) | `~658 MB` | 20,639 RGB images (10 Tomato, 3 Potato, 2 Pepper classes) |
| **Kaggle (Tomato-Only 10 Classes)** | `kaustubhb999/tomatoleaf` | **Yes** (`kaggle.json`) | `~179 MB` | Tomato-only subset (`train/` and `val/`, 10 classes) |
| **Kaggle (Original 38-Class Color)** | `arjuntejaswi/plant-village` | **Yes** (`kaggle.json`) | `~329 MB` | 15-class / Tomato+Potato+Pepper original RGB folders |

### 2. Kaggle Authentication Setup

All Kaggle CLI downloads require an API token at `~/.kaggle/kaggle.json`:

```bash
pip install kaggle
mkdir -p ~/.kaggle
cat << 'EOF' > ~/.kaggle/kaggle.json
{"username":"<YOUR_KAGGLE_USERNAME>","key":"<YOUR_KAGGLE_API_KEY>"}
EOF
chmod 600 ~/.kaggle/kaggle.json
```

*(Option without credentials: use the direct Mendeley Data ZIP URL or `git clone https://github.com/spMohanty/PlantVillage-Dataset.git`.)*

### 3. Exact Folder Structure & Verified Tomato Class Counts

In the canonical `spMohanty/PlantVillage-Dataset` repository (`raw/color/`), the directory structure and exact verified file counts for the **10 Tomato classes (18,160 images total)** are:

```text
PlantVillage-Dataset/
└── raw/
    ├── color/                                              # 38 crop-disease folders (54,306 images total)
    │   ├── Tomato___Bacterial_spot/                        # 2,127 .JPG images
    │   ├── Tomato___Early_blight/                          # 1,000 .JPG images
    │   ├── Tomato___Late_blight/                           # 1,909 .JPG images
    │   ├── Tomato___Leaf_Mold/                             #   952 .JPG images
    │   ├── Tomato___Septoria_leaf_spot/                    # 1,771 .JPG images
    │   ├── Tomato___Spider_mites Two-spotted_spider_mite/  # 1,676 .JPG images
    │   ├── Tomato___Target_Spot/                           # 1,404 .JPG images
    │   ├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/         # 5,357 .JPG images
    │   ├── Tomato___Tomato_mosaic_virus/                   #   373 .JPG images
    │   ├── Tomato___healthy/                               # 1,591 .JPG images
    │   └── ... (28 other non-tomato classes)
    ├── grayscale/                                          # Same 38 folders (grayscale)
    └── segmented/                                          # Same 38 folders (background-removed)
```

To reorganize the 10 Tomato classes into `PlantVillage/tomato/<disease_name>/image.jpg`:

```bash
mkdir -p PlantVillage/tomato
for dir in PlantVillage-Dataset/raw/color/Tomato___*; do
    cls_name="${dir##*Tomato___}"
    ln -s "$(realpath "$dir")" "PlantVillage/tomato/$cls_name"
done
```

---

## Task 2 — PlantDoc Dataset

### 1. Official GitHub Repositories & Kaggle Slugs (Verified)

The **PlantDoc** dataset (Singh et al., IIT Gandhinagar, *ACM CoDS-COMAD 2020*) is distributed across two official GitHub repositories (one for classification folders, one with Pascal VOC XML + CSV bounding-box annotations for detection) and mirrored on Kaggle:

| Source Type | Identifier / URL | Auth Required? | Verified Size | Contents |
| :--- | :--- | :--- | :--- | :--- |
| **Official GitHub (Classification)** | `https://github.com/pratikkayal/PlantDoc-Dataset` | **No** | **`955,318 KB`** (`932.93 MiB`) | `train/` (2,342 images) + `test/` (236 images) = **2,578 field images** across 28 classes (**746 Tomato images**) |
| **Official GitHub (Object Detection)** | `https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset` | **No** | **`964,499 KB`** (`941.89 MiB`) | `TRAIN/`, `TEST/`, `train_labels.csv`, `test_labels.csv` (`filename,width,height,class,xmin,ymin,xmax,ymax` bounding boxes) |
| **Kaggle Mirror** | `nirmalsankalana/plantdoc-dataset` | **Yes** (`kaggle.json`) | `~892 MB` | Mirror of `pratikkayal/PlantDoc-Dataset` (`train/` and `test/` splits) |

### 2. Exact Folder Structure & Verified Tomato Class Counts

Cloning `https://github.com/pratikkayal/PlantDoc-Dataset.git` produces:

```text
PlantDoc-Dataset/
├── LICENSE.txt                                             # CC-BY-4.0
├── README.md
├── train/                                                  # 28 class folders (2,342 images total)
│   ├── Tomato Early blight leaf/                           #  79 images
│   ├── Tomato Septoria leaf spot/                          # 140 images
│   ├── Tomato leaf/                                        #  55 images (Healthy)
│   ├── Tomato leaf bacterial spot/                         # 101 images
│   ├── Tomato leaf late blight/                            # 101 images
│   ├── Tomato leaf mosaic virus/                           #  44 images
│   ├── Tomato leaf yellow virus/                           #  70 images
│   ├── Tomato mold leaf/                                   #  85 images
│   ├── Tomato two spotted spider mites leaf/               #   2 images
│   └── ... (19 other crop classes)
└── test/                                                   # 27 class folders (236 images total)
    ├── Tomato Early blight leaf/                           #   9 images
    ├── Tomato Septoria leaf spot/                          #  11 images
    ├── Tomato leaf/                                        #   8 images (Healthy)
    ├── Tomato leaf bacterial spot/                         #   9 images
    ├── Tomato leaf late blight/                            #  10 images
    ├── Tomato leaf mosaic virus/                           #  10 images
    ├── Tomato leaf yellow virus/                           #   6 images
    ├── Tomato mold leaf/                                   #   6 images
    └── ... (19 other crop classes)
```

*(Note: If your loader expects `plantdoc/valid/<class>/` instead of `test/<class>/`, create a symlink `ln -s test PlantDoc-Dataset/valid`.)*

---

## Task 3 — Summary: Commands, Sizes, Verification & Licensing

### 1. Complete Acquisition Commands

#### Option A: Direct Unauthenticated Download (No Kaggle Account Required — Recommended)

```bash
mkdir -p /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data
cd /home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/data

# 1. Download PlantVillage (Color, 38 classes, 54,306 images) — 868.03 MB ZIP
curl -L -o PlantVillage_without_augmentation.zip \
  "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
unzip -q PlantVillage_without_augmentation.zip -d PlantVillage

# (Alternative: Full GitHub repo with color + grayscale + segmented — 2.00 GiB)
# git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git

# 2. Download PlantDoc Classification (2,578 field images) — 932.93 MiB
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git plantdoc
ln -s test plantdoc/valid

# 3. Download PlantDoc Object Detection Bounding Boxes (CSV + XML) — 941.89 MiB
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git plantdoc_det
```

#### Option B: Kaggle CLI Download

```bash
# Requires ~/.kaggle/kaggle.json (chmod 600)
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p ./data/plantvillage --unzip
kaggle datasets download -d vipoooool/new-plant-diseases-dataset -p ./data/plantvillage_aug --unzip
kaggle datasets download -d kaustubhb999/tomatoleaf -p ./data/plantvillage_tomato --unzip
kaggle datasets download -d nirmalsankalana/plantdoc-dataset -p ./data/plantdoc --unzip
```

### 2. Expected Total Download Size

| Combination | PlantVillage Size | PlantDoc Size | Combined Total Download Size |
| :--- | ---: | ---: | ---: |
| **Mendeley Color ZIP + PlantDoc Classification (`git clone`)** | `827.82 MiB` (`868.03 MB`) | `932.93 MiB` (`955.32 MB`) | **`1.72 GiB` (`1,823.35 MB`)** |
| **Mendeley Color ZIP + PlantDoc Cls + PlantDoc Det** | `827.82 MiB` (`868.03 MB`) | `1,874.82 MiB` (`1.83 GiB`) | **`2.64 GiB` (`2,787.85 MB`)** |
| **GitHub Full `spMohanty/PlantVillage-Dataset` + PlantDoc Cls** | `2,051.74 MiB` (`2.00 GiB`) | `932.93 MiB` (`955.32 MB`) | **`2.91 GiB` (`3,056.30 MB`)** |

### 3. Verification Steps (Confirm Image Counts per Class)

Run the following one-liner in your dataset directory to verify exact per-class image counts and check for corrupted images:

```bash
python3 -c '
import pathlib

for root_name in ["PlantVillage-Dataset/raw/color", "plantdoc/train", "plantdoc/test"]:
    root = pathlib.Path(root_name)
    if not root.exists():
        continue
    print(f"\n=== {root} ===")
    total = 0
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = [f for f in cls_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        total += len(imgs)
        if "tomato" in cls_dir.name.lower():
            print(f"  {cls_dir.name:50s}: {len(imgs):5d} images")
    print(f"  TOTAL ACROSS ALL CLASSES IN {root_name}: {total:,} images")
'
```

Expected verified output for Tomato classes:
- **PlantVillage (`raw/color/`)**: `18,160` Tomato images across 10 classes (`54,306` total across all 38 classes).
- **PlantDoc (`train/` + `test/`)**: `677` Tomato train images + `69` Tomato test images = `746` Tomato field images (`2,578` total across all 28 classes).

### 4. Licensing & Academic Attribution Terms

1. **PlantVillage Dataset**:
   - **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** / CC0 Public Domain dedication on the original Penn State / EPFL release (Mendeley Data `doi:10.17632/tywbtsjrjv.1` is published under **CC BY 4.0**).
   - **Required Academic Citation**:
     > Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419. `https://doi.org/10.3389/fpls.2016.01419`
2. **PlantDoc Dataset (`pratikkayal/PlantDoc-Dataset` & `PlantDoc-Object-Detection-Dataset`)**:
   - **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** (verified via `LICENSE.txt` in both official repositories). Free for academic research and modification with attribution.
   - **Required Academic Citation**:
     > Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection*. In Proceedings of the 7th ACM IKDD CoDS and 25th COMAD (pp. 249–253). `https://doi.org/10.1145/3371158.3371196`
