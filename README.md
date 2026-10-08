# CropGuard Project: Start Here

## 🌿 Project Vision
**CropGuard** is a state-of-the-art diagnostic system for tomato leaf diseases. It moves beyond simple image classification to provide a complete clinical profile of a plant, including:
- **Where** the disease is (Detection)
- **What** the disease is (Classification)
- **Which pixels** are affected (Segmentation)
- **How severe** the infection is (Severity Assessment)

## 🏗 System Architecture
The project is built on a highly efficient pipeline:
`Input Image` $\rightarrow$ `FasterNet-T0 Backbone` $\rightarrow$ `BiFPN-lite Neck` $\rightarrow$ `Multi-Task Heads` $\rightarrow$ `JSON Diagnostic Response`.

## 📁 Repository Structure
This repository is organized for professional development and easy onboarding:

- `📖 docs/`: Central documentation hub. Read the `/architecture` folder to understand the ML logic.
- `🧠 model/`: Core PyTorch implementation. 
    - `/architecture`: The structural definition of the model.
    - `/weights`: The final trained model files.
- `🌐 app/`: The deployment layer.
    - `/api`: FastAPI server that handles inference.
    - `/web`: Next.js frontend for users.
- `📱 mobile/`: Flutter mobile application for field use.
- `📊 data_pipeline/`: Scripts used to clean and annotate the dataset.
- `📁 resources/`: Raw datasets and the original research papers.

## 🚀 Quick Start

### 1. Backend API
To start the server:
```bash
cd app/api
pip install -r requirements.txt
python main.py
```
The API will be available at `http://localhost:8000` with a `/v1/predict` endpoint.

### 2. Web Frontend
To start the website:
```bash
cd app/web
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.

## 🛠 Development Roadmap
This project is designed to be iteratively improved. Current planned upgrades include:
1. **Guided Upsampling (GUM)** to fix resolution loss in segmentation.
2. **Knowledge Distillation** to bring large-model intelligence to our lightweight backbone.
3. **Confidence-Weighted Fusion** for more robust severity scoring.

---
*Developed as a professional implementation of hybrid deep learning for agricultural diagnostics.*
