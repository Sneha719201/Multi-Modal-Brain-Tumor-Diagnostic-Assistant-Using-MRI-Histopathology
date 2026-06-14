# Multi-Modal Brain Tumor Diagnostic Assistant Using MRI + Histopathology

A Streamlit-based AI dashboard for brain tumor diagnostic support using:
- MRI image classification
- Histopathology / biopsy image classification
- Multi-modal evidence fusion
- Grad-CAM style visual explanation
- Tumor burden and severity estimation
- Auto-generated PDF diagnostic report

> ⚠️ This project is for educational/research purposes only. It is not a medical diagnostic device.

## Project Features

- Upload MRI brain scan
- Upload biopsy / histopathology image
- Predict tumor class and confidence
- Generate heatmap visualization
- Estimate tumor burden percentage
- Classify severity as Mild / Moderate / Severe
- Fuse MRI + biopsy results
- Download clinical-style PDF report

## Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- OpenCV
- NumPy
- Pandas
- Matplotlib
- ReportLab
- Pillow

## Dataset References

1. Brain Tumor MRI Dataset - Kaggle, Masoud Nickparvar
2. Brain Tumor Histopathology / H&E stained slide dataset - Kaggle

## Folder Structure

```text
brain-tumor-multimodal-ai/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── predict.py
│   ├── explainability.py
│   ├── fusion.py
│   └── report_generator.py
│
├── training/
│   ├── train_mri_model.py
│   └── train_biopsy_model.py
│
├── models/
│   └── .gitkeep
│
├── data/
│   ├── sample_mri/
│   └── sample_biopsy/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/brain-tumor-multimodal-ai.git
cd brain-tumor-multimodal-ai

python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Model Files

Place trained model files inside the `models/` folder:

```text
models/mri_model.keras
models/biopsy_model.keras
```

If model files are not present, the dashboard runs in demo mode using image-based mock predictions.

## Training MRI Model

Expected MRI dataset structure:

```text
dataset_mri/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Run:

```bash
python training/train_mri_model.py --data_dir path/to/dataset_mri --epochs 10
```

## Training Biopsy Model

Expected biopsy dataset structure:

```text
dataset_biopsy/
├── benign/
└── malignant/
```

Run:

```bash
python training/train_biopsy_model.py --data_dir path/to/dataset_biopsy --epochs 10
```

## GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: multi-modal brain tumor diagnostic assistant"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/brain-tumor-multimodal-ai.git
git push -u origin main
```

## Disclaimer

This system is intended only for academic demonstration and research learning. It must not be used for real clinical decision-making.
