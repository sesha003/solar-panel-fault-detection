# ☀️ Solar Panel Fault Detection & Inspection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED.svg)](https://www.docker.com/)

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

## 🚀 Quick Start Guide

### 1. Set Up Virtual Environment (`env`)
```bash
# Create virtual environment
python -m venv env

# Activate environment (Windows PowerShell)
.\env\Scripts\Activate.ps1

# Activate environment (Linux / macOS)
source env/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to view the application!
