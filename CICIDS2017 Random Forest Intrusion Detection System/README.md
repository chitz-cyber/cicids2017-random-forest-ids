# CICIDS2017 Random Forest Intrusion Detection System

A machine learning-based Intrusion Detection System (IDS) that uses a Random Forest classifier to distinguish between normal (benign) and malicious network traffic using the CICIDS2017 dataset.

---

## Overview

This project demonstrates how machine learning can improve network security by automatically detecting cyber attacks from network traffic.

The workflow includes:

- Data preprocessing and cleaning
- Feature selection
- Model training using Random Forest
- Model evaluation
- Performance visualization

The classifier learns patterns from labelled network traffic and predicts whether new traffic is **Benign** or **Attack**.

---

## Dataset

Dataset used:

**CICIDS2017 (Canadian Institute for Cybersecurity Intrusion Detection Dataset)**

The full dataset is **not included** in this repository due to its large size.

---

## Features

- Data cleaning and preprocessing
- Binary classification (Benign vs Attack)
- Random Forest machine learning model
- Confusion Matrix
- Accuracy evaluation
- Precision, Recall and F1-Score
- ROC Curve
- Feature Importance visualization

---

## Project Structure

```
cicids2017-random-forest-ids/
│
├── models/
├── outputs/
├── preprocess_data.py
├── train_random_forest.py
├── evaluate_model.py
├── config.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Machine Learning Model

The project uses the **Random Forest Classifier**.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

Advantages include:

- High accuracy
- Reduced overfitting
- Handles large datasets
- Performs well on network traffic classification

---

## Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | 99.77% |
| Precision | 99.60% |
| Recall | 99.70% |
| F1-Score | 99.65% |
| ROC-AUC | 0.9998 |

---

## Confusion Matrix

| | Predicted Benign | Predicted Attack |
|---|---:|---:|
| Actual Benign | 11,945 | 23 |
| Actual Attack | 17 | 5,688 |

---

## Screenshots

### Confusion Matrix

*(Add your confusion_matrix.png here)*

### ROC Curve

*(Add your roc_curve.png here)*

### Feature Importance

*(Add your feature_importance.png here)*

---

## Installation

Clone the repository:

```bash
git clone https://github.com/chitz-cyber/cicids2017-random-forest-ids.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python train_random_forest.py
```

---

## Future Improvements

- Multi-class attack classification
- Real-time packet classification
- Live traffic monitoring
- Flask web dashboard
- Explainable AI (SHAP)
- Deep Learning comparison

---

## Educational Purpose

This repository was developed as part of a university cybersecurity and machine learning project to demonstrate practical intrusion detection using supervised learning techniques.

---

## Author

**Tanatswa Chitate**

Computer Networking & Security Student

GitHub: https://github.com/chitz-cyber

---

## License

This project is licensed under the MIT License.
