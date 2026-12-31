[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-hearthealth-system-3zritgzsxcw5gzhfvxzcsj.streamlit.app)
# ❤️ AI Heart Health System

An AI-powered healthcare application that predicts cardiovascular disease risk using machine learning and provides interactive health insights through a Streamlit dashboard.

---

## 🚀 Live Demo

👉 **Try the AI Heart Health System**

https://ai-hearthealth-system-3zritgzsxcw5gzhfvxzcsj.streamlit.app

---

## 📌 Project Overview

This project demonstrates how machine learning can assist in cardiovascular disease risk prediction using clinical healthcare data.

The system integrates data preprocessing, model training, prediction, and visualization into an interactive Streamlit application.

---

## 🎯 Project Objectives

- Predict cardiovascular disease risk
- Demonstrate machine learning in healthcare
- Build an interactive AI prediction system
- Support healthcare data analysis

---

## 📂 Dataset

- Cleveland Heart Disease Dataset
- Clinical healthcare records
- Structured tabular dataset
- Binary classification problem

---

## 🛠 Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SQLite
- Streamlit
- Plotly

---

## 🤖 Machine Learning Workflow

- Data Cleaning
- Feature Engineering
- Model Training
- Model Evaluation
- Risk Prediction
- Dashboard Visualization

---

## 📁 Project Structure

```text
dashboard/
data/
models/
reports/
docs/

01_import_excel_to_database.py
02_check_database.py
03_train_model.py
04_user_prediction.py
05_generate_dashboard_insights.py
```

---

## 📊 Model Evaluation

- Logistic Regression Accuracy: **86.89%**
- Random Forest Accuracy: **90.16%**
- Best ROC-AUC Score: **95.51%**

The Random Forest model achieved the highest classification accuracy, while the best model produced a ROC-AUC score of 95.51%.

---

## 🔒 Privacy

- 訪客輸入的姓名與健康資料只保留在自己的瀏覽階段（session），不寫入共用檔案，重新整理後即清除。
- 本機若需保留紀錄，啟動前設定環境變數 `HEART_PERSIST=1`；公開部署請勿啟用。
- 本專案為研究展示，不提供醫療診斷。

---

## 💼 Business Value

This project demonstrates how AI and machine learning can support healthcare professionals by transforming clinical data into meaningful cardiovascular risk predictions.

---

## 📷 System Preview

![AI Heart Health System](ai心血管.png)

---

## 👩‍💻 Author

**Shan-Wei Chang**

Frontend Development | AI Applications | System Integration
