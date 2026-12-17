# COVID-19 Chest X-Ray Detection using CNN

An end-to-end deep learning project that classifies chest X-ray images into **COVID-19 Positive** or **Normal** using a custom Convolutional Neural Network (CNN) built with TensorFlow/Keras and deployed via an interactive **Streamlit** web application.

> **Medical Disclaimer:** This project is built strictly for educational and research purposes. It is not a certified medical device and must not be used for clinical diagnosis or treatment decisions.

---

## Project Structure

```text
covid/
├── covid19_xray_cnn.ipynb      # Jupyter Notebook for preprocessing, CNN training & evaluation
├── app.py                      # Streamlit web frontend for real-time X-ray inference
├── requirements.txt            # Python dependencies for local & cloud deployment
├── class_indices.json          # Class label mapping generated during training
├── covid19_cnn_model.keras     # Trained Keras CNN model weights & architecture
└── .gitignore                  # Excludes virtual environments, datasets, and sensitive keys
```

---

## Model Architecture & Training Overview

* **Input Shape:** `224 x 224 x 3` (RGB chest X-ray images normalized by `1./255`)
* **Feature Extraction:** Stacked `3x3` `Conv2D` layers (`32` and `64` filters with `ReLU` activation), `MaxPooling2D (2x2)`, and `Dropout (0.25)` to prevent overfitting on small datasets.
* **Classification Head:** `Flatten` -> `Dense(64, activation='relu')` -> `Dropout(0.5)` -> `Dense(1, activation='sigmoid')`.
* **Data Augmentation:** Real-time rescaling, `shear_range=0.2`, `zoom_range=0.2`, and `horizontal_flip=True` via Keras `ImageDataGenerator`.
* **Optimization:** Compiled with `binary_crossentropy` loss and the `adam` optimizer.

---

## Local Setup & Running the App (Windows PowerShell)

### 1. Clone the Repository
```powershell
git clone https://github.com/poornimz/covid.git
cd covid
```

### 2. Create & Activate Virtual Environment
```powershell
python -m venv .covid
.\.covid\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Streamlit App
```powershell
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## Retraining the Model (Optional)

1. Organize your chest X-ray dataset in the root directory as:
   ```text
   CovidDataset/
   ├── Train/
   │   ├── Covid/
   │   └── Normal/
   └── Val/
       ├── Covid/
       └── Normal/
   ```
2. Open `covid19_xray_cnn.ipynb` in Jupyter or VS Code and run all cells to train the network and export updated `covid19_cnn_model.keras` and `class_indices.json` files.

---

## AWS EC2 Deployment Summary

1. Provision an **Ubuntu Server 24.04 LTS** EC2 instance (`t3.medium` or larger, 20 GB storage) and open **Port `8501`** in the Security Group inbound rules.
2. Transfer project files (`app.py`, `requirements.txt`, `covid19_cnn_model.keras`, `class_indices.json`) to `/home/ubuntu/covid19-webapp`.
3. Install dependencies inside a Python virtual environment and configure a `systemd` service (`streamlit-covid.service`) to run:
   ```bash
   streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
   ```
4. Access the live app at `http://<YOUR-EC2-PUBLIC-IP>:8501`.
