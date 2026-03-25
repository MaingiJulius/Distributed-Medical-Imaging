# Distributed Multi-Class Medical Imaging Classification

## Project Overview
This project addresses healthcare disparities by developing a Distributed Machine Learning (DML) system for Chest X-ray classification. The system is designed to allow rural and urban healthcare centers to collaborate on a global diagnostic model without sharing sensitive patient data.

## Features
- **Multi-Class Classification**: Identifies 5 categories: Normal, Pneumonia, COVID-19, Tuberculosis, and Lung Opacity.
- **Distributed Learning Simulation**: Implements Weight Averaging to combine knowledge from Rural and Urban nodes.
- **Modular Notebooks**: 5 short, hyper-commented Jupyter notebooks for each phase of the ML pipeline.
- **Streamlit Deployment**: Interactive web app for clinicians to upload images and get predictions.

## Project Structure
- `notebooks/`: Modular notebooks for data loading, preprocessing, modeling, training, and evaluation.
- `app.py`: Streamlit application.
- `data/`: Local storage for datasets (downloaded via notebooks).
- `models/`: Stores the trained `.h5` model.
- `outputs/`: Stores confusion matrices and evaluation reports.

## Getting Started
1. **Prerequisites**: Install requirements:
   ```bash
   pip install numpy pandas matplotlib scikit-learn tensorflow streamlit pillow opencv-python
   ```
2. **Data Acquisition**:
   - Open `notebooks/01_data_loading.ipynb`.
   - Ensure you have your `kaggle.json` API key.
   - Run the notebook to download the 5 condition datasets.
3. **Training**:
   - Run notebooks `02` through `04` sequentially to preprocess data, build the model, and perform distributed training.
4. **Deployment**:
   - Run the Streamlit app:
     ```bash
     streamlit run app.py
     ```

## Dataset Sources
- **Pneumonia**: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **COVID-19 & Lung Opacity**: [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
- **Tuberculosis**: [Tuberculosis (TB) Chest X-ray Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-chest-xray-dataset)
