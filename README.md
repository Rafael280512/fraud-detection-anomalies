# Fraud Detection in Credit Card Transactions

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)

## 📊 Project Overview

Advanced machine learning project for detecting fraudulent credit card transactions using multiple classification algorithms. This project implements a complete ML pipeline including data preprocessing, model training, hyperparameter tuning, custom threshold optimization, and SHAP-based explainability analysis.

**Best Result**: XGBoost with custom threshold tuning achieving **F1-Score of 0.83** with 79% recall and 87% precision on fraud detection.

## 📈 Models Implemented

| Model | Precision | Recall | F1-Score | AUC-ROC |
|-------|-----------|--------|----------|----------|
| Logistic Regression | 0.85 | 0.63 | 0.73 | 0.961 |
| Random Forest | 0.80 | 0.79 | 0.80 | 0.976 |
| Random Forest + SMOTE | 0.42 | 0.84 | 0.56 | - |
| XGBoost | 0.60 | 0.82 | 0.70 | 0.980 |
| **XGBoost + Threshold Tuning** | **0.87** | **0.79** | **0.83** | - |

## 🔧 Features & Techniques

✅ **Data Preprocessing**
- Log transformation of Amount feature
- StandardScaler normalization
- Stratified train/test split (75/25)
- Extreme class imbalance handling

✅ **Advanced Methods**
- SMOTE (Synthetic Minority Over-sampling Technique)
- GridSearchCV hyperparameter tuning
- Custom threshold optimization using Precision-Recall curves

✅ **Explainability**
- SHAP (SHapley Additive exPlanations) analysis
- Feature importance visualization
- Model interpretation for business decisions

✅ **Model Evaluation**
- Confusion Matrix visualization
- ROC-AUC curve comparison
- Precision-Recall trade-off analysis
- Classification reports with multiple metrics

## 📁 Project Structure

```
fraud-detection-anomalies/
├── fraud_detection.ipynb          # Complete ML pipeline notebook
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── .gitignore                     # Git ignore rules
```

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Rafael280512/fraud-detection-anomalies.git
cd fraud-detection-anomalies
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Notebook
Open `fraud_detection.ipynb` in Jupyter/Google Colab and run all cells:
```bash
jupyter notebook fraud_detection.ipynb
```

## 📊 Dataset

- **Source**: TensorFlow Credit Card Fraud Detection Dataset
- **Size**: 284,807 transactions
- **Features**: 30 (PCA-transformed) + Amount + Class
- **Class Distribution**: 
  - Normal: 284,315 (99.83%)
    - Fraudulent: 492 (0.17%)

    ## 🛠 Technologies Used

    - **Python 3.8+**
    - **scikit-learn** - Machine learning algorithms
    - **XGBoost** - Gradient boosting classifier
    - **SHAP** - Model explainability
    - **imbalanced-learn** - SMOTE implementation
    - **pandas** - Data manipulation
    - **NumPy** - Numerical computing
    - **Matplotlib & Seaborn** - Data visualization

    ## 📝 Key Results

    ### Threshold Optimization Impact
    By tuning the decision threshold from 0.5 to 0.9441, we achieved:
    - **Precision improvement**: 60% → 87% (+45%)
    - **Recall maintained**: 82% → 79% (-3%)
    - **F1-Score improvement**: 70% → 83% (+18%)

    ### SHAP Feature Importance (Top 5)
    1. **V14** - Most influential feature
    2. **Time** - Transaction timing matters
    3. **V18** - Second most important PCA component
    4. **V19** - Third important component
    5. **Amount_log** - Logarithmic amount feature

    ## 🎯 Model Selection Insights

    **Why XGBoost?**
    - Superior AUC-ROC (0.9804) compared to other models
    - Better handling of class imbalance through scale_pos_weight
    - Faster inference time vs Random Forest
    - More interpretable through SHAP analysis

    **Threshold Tuning Importance**
    - Default threshold (0.5) is rarely optimal for imbalanced datasets
    - Fraud detection requires balancing precision (false alarm cost) vs recall (missed fraud cost)
    - Business context determines optimal threshold

    ## 📚 Methodology

    1. **Data Loading & Exploration** - Class distribution analysis
    2. **Feature Engineering** - Log transformation and normalization
    3. **Train/Test Split** - Stratified split to maintain class distribution
    4. **Model Training** - Four different classifiers trained
    5. **Hyperparameter Tuning** - XGBoost parameter optimization
    6. **Threshold Optimization** - Custom threshold finding using PR curves
    7. **Model Comparison** - Comprehensive evaluation metrics
    8. **Explainability Analysis** - SHAP plots for feature importance
    9. **Performance Visualization** - Confusion matrices and ROC curves

    ## 🎓 Learning Outcomes

    This project demonstrates:
    - Complete ML pipeline from data to production-ready model
    - Handling extreme class imbalance in real-world datasets
    - Advanced techniques: SMOTE, SHAP, threshold optimization
    - Importance of business-aligned metrics (Recall for fraud detection)
    - Trade-offs in model selection and hyperparameter tuning

    ## 📄 License

    MIT License - feel free to use this project for educational or commercial purposes.

    ## 👤 Author

    **Rafael280512**  
    Machine Learning & Data Science Enthusiast  
    GitHub: [@Rafael280512](https://github.com/Rafael280512)

    ## 🙏 Acknowledgments

    - TensorFlow for the credit card fraud dataset
    - DIO (Digital Innovation One) for the project framework
    - scikit-learn, XGBoost, and SHAP communities

    ---

    ⭐ If you found this project helpful, please consider giving it a star!
    
