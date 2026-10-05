# ☀️ Solar Panel Fault Detection & Inspection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An automated **Computer Vision & Deep Learning Application** powered by **Transfer Learning (VGG16)** to classify solar panel surface conditions and detect physical, electrical, and environmental defects.

---

## 📌 Project Overview

Solar panel (photovoltaic) efficiency significantly decreases when surfaces are obstructed by dust, snow, bird droppings, or physical/electrical faults. Manual inspection of large solar farms is time-consuming and labor-intensive.

This repository provides an end-to-end machine learning pipeline and interactive **Streamlit Web Application** that enables automated visual inspection of solar panels using aerial or close-up imagery.

---

## 🎯 Supported Fault Categories

The deep learning model categorizes solar panel images into **6 distinct classes**:

| Category | Description | Impact on Solar Efficiency |
| :--- | :--- | :--- |
| **`Clean`** | Pristine solar panel surface | Optimal power generation baseline |
| **`Dusty`** | Dust and dirt accumulation | Reduced sunlight absorption |
| **`Bird-drop`** | Acidic bird droppings on glass | Hot-spot creation & localized cell degradation |
| **`Physical-Damage`** | Micro-cracks, hail damage, broken glass | Structural failure & open-circuit risk |
| **`Electrical-Damage`** | Burnt cells, wiring faults, surge damage | Complete module power failure & fire hazard |
| **`Snow-Covered`** | Heavy snow coverage blocking panels | Total temporary loss of solar generation |

---

## 🧠 Model Architecture & Transfer Learning

- **Backbone**: **VGG16** (pre-trained on ImageNet)
- **Input Dimensions**: $244 \times 244 \times 3$ RGB images
- **Feature Extractor**: 5 Convolutional blocks ($64 \to 128 \to 256 \to 512 \to 512$ filters)
- **Classifier Head**:
  - Global Average Pooling 2D
  - Dense Hidden Layer (ReLU, Dropout for regularization)
  - Softmax Output Layer (6 Class Probabilities)
- **Training Strategy**: Two-phase fine-tuning with categorical cross-entropy loss and Adam optimizer.

---

## 📂 Project Structure

```text
solar-panel-fault-detection/
├── Solar Panel Project/
│   ├── app.py                                        # Interactive Streamlit Web App
│   ├── class_names.json                              # Class labels configuration
│   ├── cnn-vgg16-used-for-solar-panel-fault-detection.ipynb # Training & Evaluation Notebook
│   ├── solar_panel_fault_detection_explanation.md   # Deep Dive Technical Documentation
│   ├── requirements.txt                              # Python dependencies
│   ├── Dockerfile                                    # Docker container definition
│   └── docker-compose.yml                            # Docker compose setup
├── .gitignore                                         # Ignored binaries, envs & caches
└── README.md                                          # Project Documentation
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/sesha003/solar-panel-fault-detection.git
cd solar-panel-fault-detection/"Solar Panel Project"
```

### 2. Set Up Virtual Environment (`env`)
```bash
# Create virtual environment
python -m venv env

# Activate environment (Windows PowerShell)
.\env\Scripts\Activate.ps1

# Activate environment (Linux / macOS)
source env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to use the interactive dashboard!

---

## 🐳 Docker Support

To run the application inside a lightweight Docker container:

```bash
cd "Solar Panel Project"

# Build and run using Docker Compose
docker-compose up --build
```
Access the application at `http://localhost:8501`.

---

## 📊 Model Evaluation & Notebook

The model training workflow, confusion matrix, loss curves, and feature map visualizations are fully documented inside:
- [`cnn-vgg16-used-for-solar-panel-fault-detection.ipynb`](./Solar%20Panel%20Project/cnn-vgg16-used-for-solar-panel-fault-detection.ipynb)
- [`solar_panel_fault_detection_explanation.md`](./Solar%20Panel%20Project/solar_panel_fault_detection_explanation.md)

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
