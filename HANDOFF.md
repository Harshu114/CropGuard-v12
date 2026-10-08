# 🤝 Project Handoff: CropGuard Final Version

## 🎯 Project Overview
**CropGuard** is a professional-grade, multi-task deep learning system for tomato leaf disease diagnostics. It moves beyond simple classification by providing a holistic "disease profile" including **Detection, Classification, Segmentation, and Severity Assessment** in a single forward pass.

The system is designed for extreme efficiency, utilizing a **FasterNet-T0** backbone (~2.6M parameters) to enable high-performance inference on server-side CPUs or mobile devices.

---

## 🛠️ Technical Architecture
The project implements a custom hybrid architecture:
- **Backbone:** `FasterNet-T0` (via `timm`), extracting features at C2 (stride 4), C3, C4, and C5.
- **Neck:** `BiFPN-lite` (Bidirectional Feature Pyramid Network) with learnable, softmax-normalized fusion weights for cross-scale feature enrichment.
- **Heads:**
    - **Detection:** Decoupled Head (YOLOv8-style) for bounding boxes.
    - **Classification:** Multi-level SE-pooling $\rightarrow$ GAP $\rightarrow$ MLP.
    - **Segmentation:** `LightHamLiteDecoder` featuring a **Guided Upsampling Module (GUM)** that uses $P2$ features to refine lesion masks.
    - **Severity:** Gated Multimodal Fusion that combines embeddings from the other three heads with the lesion area ratio.

---

## 📂 Repository Structure
The project is strictly organized into the `CropGuard_Final/` directory:
- `🧠 model/`: 
    - `/architecture`: Modular PyTorch definitions (`backbone.py`, `neck.py`, `heads.py`).
    - `/training`: Optimized Kaggle training scripts (`train_kaggle.py`).
- `📊 data_pipeline/`: Professional data engineering scripts.
    - `source_data.py`: Unifies disparate datasets into a standard format.
    - `validate_dataset.py`: Performs pHash deduplication, blur detection, and label consistency audits.
    - `augment_pipeline.py`: Implements "Field Simulation" augmentations.
- `🌐 app/`: Full-stack deployment (FastAPI Backend + Next.js Frontend).
- `📱 mobile/`: Flutter application source code.
- `📖 docs/`: Exhaustive architectural and deployment documentation.

---

## 🚀 Current Status & Next Steps

### ✅ Completed:
- [x] Architecture Design & Implementation (FasterNet + BiFPN + GUM).
- [x] Task-Specific Residual Adapters integrated.
- [x] Professional Data Pipeline developed.
- [x] Kaggle-optimized training script with Mixed Precision (AMP).
- [x] Full-stack API and Frontend integration.
- [x] Project modularization and professional documentation.

### ⏳ Pending/Next Steps:
- **Final Training Run:** Execute the `train_kaggle.py` script on a GPU P100 instance using a verified "Gold Standard" dataset.
- **Weight Export:** Download the final `.pt` weights and integrate them into the FastAPI server.
- **End-to-End Validation:** Test the full pipeline from Image Upload $\rightarrow$ Model Inference $\rightarrow$ Frontend Visualization.

## 🔑 Developer Notes
- **Kaggle Setup:** Use GPU P100. Ensure the dataset is uploaded as a zip and the `RAW_DATA_PATH` in the notebook is correctly set.
- **Dependency:** The project relies on `timm` for the backbone and `albumentations` for the data pipeline.
- **Model Input:** 320x320 RGB images.
