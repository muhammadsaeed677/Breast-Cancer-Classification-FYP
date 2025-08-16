# Breast Cancer Classification (Final Year Project)

This project presents a **Breast Cancer Classification system** using **DenseNet121** and **ResNet101** deep learning models.  
It is designed to classify **breast ultrasound images** into three categories:  
- **Normal**  
- **Benign** (non-cancerous)  
- **Malignant** (cancerous)  

The system leverages **transfer learning** and a **Streamlit web interface** for real-time diagnosis.

---

## 🚀 Features
- Deep learning models: **ResNet101** and **DenseNet121** (transfer learning)  
- Classifies ultrasound images into **normal, benign, malignant**  
- High accuracy: **DenseNet121 (98%)**, **ResNet101 (96%)**  
- Data preprocessing and augmentation for robustness  
- **Web deployment** using Streamlit for easy usage  
- User-friendly GUI to upload an image and get prediction instantly  

---

## 📊 Dataset
- **BUSI (Breast Ultrasound Images Dataset)** from Kaggle  
- Contains **780 images** across three classes: Normal, Benign, Malignant  
- Images resized to **224×224** and normalized  
- Train/Validation/Test split: **70/15/15**  

---

## ⚙️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/muhammadsaeed677/Breast-Cancer-Classification-FYP.git
   cd Breast-Cancer-Classification-FYP
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux/Mac
   venv\Scripts\activate         # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

1. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open the URL generated (e.g., `http://localhost:8501`) in your browser.  
3. Select model (**DenseNet121** or **ResNet101**).  
4. Upload a breast ultrasound image (png/jpg/jpeg).  
5. Get real-time classification result.  

---

## 📈 Results
- **DenseNet121** → Accuracy: **98.29%**  
- **ResNet101** → Accuracy: **96.58%**  
- Both models show strong generalization and clinical reliability.  

---

## 🛠️ Tech Stack
- **Python**  
- **TensorFlow / Keras**  
- **Streamlit**  
- **NumPy, Pandas, Matplotlib, Seaborn**  
- **Scikit-learn**  

---

## 👨‍💻 Authors
- Muhammad Saeed – 677-FBAS/BSIT4/F21  
- Khalid Hassan Abdikadir – 642-FBAS/BSIT4/F21  
- **Supervised By:** Mr. Abid Jameel  

---

## 📜 License
This project is developed for academic purposes (Final Year Project, 2025 – IIUI).  
