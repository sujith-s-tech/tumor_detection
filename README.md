# 🧠 Brain Tumor Detection — AI-Powered MRI Classifier

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Val%20F1-94.96%25-4CAF50?style=for-the-badge"/>
</p>

<p align="center">
  A deep-learning project that classifies brain MRI scans into <strong>4 categories</strong>
  (Glioma, Meningioma, No Tumor, Pituitary) using a Custom CNN model trained with PyTorch,
  served via a premium dark-themed Streamlit web application.
</p>

---

## 📸 App Preview

| Upload Panel | Analysis Result |
|:---:|:---:|
| Upload any MRI image | Real-time class prediction + confidence bars |

---

## 🗂️ Project Structure

```
mini_project_5 Tumor detection/
│
├── app.py                          # Streamlit web application
├── best_model_final.h5             # Best trained model (Custom CNN weights)
├── dataset_exploration_New.ipynb   # Full training notebook (Phases 1–8)
│
├── Tumour/                         # Dataset (gitignored — download separately)
│   ├── train/
│   ├── valid/
│   └── test/
│
└── requirements.txt                # Python dependencies
```

---

## 🧬 Detectable Tumor Classes

| Class | Icon | Description | Severity |
|-------|------|-------------|----------|
| **Glioma** | 🔴 | Tumor in glial cells of the brain or spine. Most common primary brain tumor. | High |
| **Meningioma** | 🟠 | Tumor in the meninges (membranes surrounding the brain). Usually benign. | Medium |
| **No Tumor** | 🟢 | Normal MRI scan — no signs of a brain tumor detected. | None |
| **Pituitary** | 🔵 | Tumor in the pituitary gland, usually non-cancerous. Affects hormone production. | Medium |

---

## 🏗️ Model Architecture

The project trains and compares **5 deep learning models**:

| Phase | Model | Architecture |
|-------|-------|-------------|
| Phase 3 | Custom CNN | 4 Conv blocks → FC layers (from scratch) |
| Phase 4 | EfficientNet-B0 | Transfer learning, fine-tuned classifier |
| Phase 5 | ResNet-50 | Transfer learning, fine-tuned FC layer |
| Phase 6 | EfficientNetV2-S | Transfer learning, fine-tuned classifier |
| Phase 7 | MobileNetV2 | Transfer learning, fine-tuned classifier |

**Phase 8** performs a full model comparison across Accuracy, Loss, Precision, Recall, F1-Score, and AUC-ROC — then saves the best model as `best_model_final.h5`.

### Custom CNN Architecture

```
Input (3 × 224 × 224)
  → Conv2d(3→32, k=4) + ReLU + MaxPool(3)
  → Conv2d(32→64, k=4) + ReLU + MaxPool(3)
  → Conv2d(64→128, k=4) + ReLU + MaxPool(3)
  → Conv2d(128→128, k=4) + ReLU
  → Flatten → FC(1152→512) + ReLU + Dropout(0.5)
  → FC(512→4)  [logits]
```

---

## 📊 Training Results

| Metric | Value |
|--------|-------|
| Validation F1-Score | **94.96%** |
| Classes | 4 |
| Input Size | 224 × 224 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Early Stopping | Yes (patience = 7) |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/sujith-s-tech/tumor_detection.git
cd tumor_detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the Brain Tumor MRI Dataset from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and place it in a `Tumour/` folder with the following structure:

```
Tumour/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── no_tumor/
│   └── pituitary/
├── valid/
└── test/
```

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will be available at **http://localhost:8501**

---

## 📓 Notebook — Training Pipeline

Open `dataset_exploration_New.ipynb` and run phases sequentially:

| Phase | Description |
|-------|-------------|
| Phase 1 | Dataset Inspection & EDA |
| Phase 2 | PyTorch Data Pipeline (transforms, DataLoaders) |
| Phase 3 | Custom CNN — training from scratch |
| Phase 4 | EfficientNet-B0 — transfer learning |
| Phase 5 | ResNet-50 — transfer learning |
| Phase 6 | EfficientNetV2-S — transfer learning |
| Phase 7 | MobileNetV2 — transfer learning |
| Phase 8 | Model Comparison & Best Model Saving as `.h5` |

---

## 📦 Requirements

```
torch>=2.0.0
torchvision>=0.15.0
streamlit>=1.32.0
h5py>=3.9.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 🌐 Streamlit App Features

- **Dark glassmorphism** UI with gradient backgrounds
- **Real-time inference** on uploaded MRI scans
- **Confidence bars** for all 4 classes
- **Color-coded result** (red = tumor detected, green = no tumor)
- **Tumor class reference** cards with severity labels
- **Medical disclaimer** prominently displayed
- Supports JPG, PNG, BMP, WEBP, TIFF formats

---

## ⚠️ Disclaimer

> This tool is for **educational purposes only** and is **not** a substitute for professional medical diagnosis. Always consult a qualified medical professional for health-related decisions.

---

## 👨‍💻 Author

**Sujith S** · [GitHub](https://github.com/sujith-s-tech)

---

## 📄 License

This project is licensed under the MIT License.
