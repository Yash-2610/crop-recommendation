# 🌱 Crop Recommendation System using Random Forest (Flask Deployment)

This project predicts the most suitable crop to grow based on soil nutrients and environmental parameters.  
It uses **Machine Learning** and is deployed using a **Flask Web Application**.

---

## 🚀 Overview

Farmers need guidance to choose the right crop for their land.  
This system:
- Reads soil and environmental inputs
- Preprocesses them using `StandardScaler`
- Reduces noise using `PCA (95% variance kept)`
- Predicts crop using **Random Forest**
- Displays results in a user-friendly Flask webpage

---

## 🧠 Machine Learning Pipeline

### 🔎 1. Data Preprocessing
| Technique | Purpose |
|-----------|---------|
| StandardScaler | Normalize feature values |
| PCA (95% variance) | Reduce dimensionality + noise |
| Train/Test Split | 80% train, 20% test |

### 🌳 2. Model Used: **Random Forest Classifier**
✔ Great for tabular + non-linear data  
✔ Reduces overfitting  
✔ Produces stable predictions  



### 💾 3. Files Saved using Joblib
| File | Purpose |
|------|---------|
| scalar.pkl | Scaler for normalizing input |
| model.pkl | Trained ML model |
| pca.pkl | PCA transformer |
| features.pkl | List of features for prediction |
| accuracy.pkl | Model accuracy |

---

## 🖥️ Flask Web App Workflow

📌 User enters soil + environment inputs  
📌 Data → scaled (scalar.pkl)  
📌 Scaled data → PCA transform (pca.pkl)  
📌 Transformed data → Prediction (model.pkl)  
📌 Result displayed on web page 🎉

---

## 📂 Project Structure

│── app.py 
│── Crop_recommendation.py 
│── templates/
│ └── index.html 
│── model/
│ ├── scalar.pkl
│ ├── model.pkl
│ ├── pca.pkl
│ ├── accuracy.pkl
│ └── features.pkl
│── Crop_recommendation.csv



## 💻 Install Dependencies

` pip install -r requirements.txt`