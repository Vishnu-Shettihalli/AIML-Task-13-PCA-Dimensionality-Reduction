# 🧠 PCA – Dimensionality Reduction on Digits Dataset  
**AI & ML Internship | Task 13**

---

## 📌 Task Objective
The objective of this task is to understand and implement **Principal Component Analysis (PCA)** for dimensionality reduction on image data. The task focuses on learning how PCA compresses high-dimensional data, how much variance is retained after reduction, and how dimensionality reduction impacts machine learning model performance.

This task also aims to build intuition around the **trade-off between feature reduction and information loss**.

---

## 📂 Dataset Description
- **Dataset Used**: Scikit-learn Digits Dataset  
- **Number of Samples**: 1,797  
- **Image Size**: 8 × 8 grayscale images  
- **Original Feature Count**: 64 (flattened pixel values)  
- **Target Classes**: Digits 0 to 9  

Each image was flattened into a 64-dimensional feature vector before applying PCA.

---

## 🛠 Tools & Technologies
- Python  
- NumPy  
- Matplotlib  
- Scikit-learn  

---

## 🔬 Approach & Methodology

### 1️⃣ Data Loading and Exploration
The digits dataset was loaded using Scikit-learn. Sample images were visualized to understand the structure of the data. Each image was then flattened into a numerical feature vector suitable for PCA.

---

### 2️⃣ Feature Scaling
Before applying PCA, **StandardScaler** was used to standardize the features to zero mean and unit variance.

**Reason:**  
PCA is a variance-based technique and is sensitive to feature scale. Without scaling, features with larger numeric ranges can dominate the principal components and lead to misleading results.

---

### 3️⃣ Applying PCA with Multiple Components
PCA was applied using different numbers of components:
- 2
- 10
- 30
- 50

For each configuration, the **total explained variance ratio** was calculated to measure how much information was retained after dimensionality reduction.

---

### 4️⃣ Explained Variance Analysis
Two key plots were generated:
- **Explained Variance Bar Plot** for selected component counts
- **Cumulative Explained Variance Curve** across all components

These visualizations helped identify how variance accumulates as more principal components are added.

---

### 5️⃣ Selecting Optimal Number of Components
Based on the cumulative explained variance curve:
- **30 principal components** were selected
- This configuration retained approximately **90% of the original variance**
- Feature dimensionality was reduced from **64 → 30**

This choice provided a good balance between dimensionality reduction and information preservation.

---

### 6️⃣ Model Training & Performance Comparison
A **Logistic Regression** classifier was trained on:
- The original scaled dataset (64 features)
- The PCA-reduced dataset (30 features)

Both models used the same train-test split to ensure a fair comparison.

---

### 7️⃣ 2D PCA Visualization
PCA with **2 components** was used to project the dataset into 2D space.  
A scatter plot was generated to visualize how digit classes are distributed after dimensionality reduction.

Although PCA is an unsupervised technique, the visualization showed that several digit classes naturally form distinguishable clusters, indicating that PCA preserves meaningful structure in the data.

---

## 📊 Results & Observations

- PCA significantly reduced feature dimensionality while retaining most of the variance
- Logistic Regression achieved comparable accuracy on both original and reduced datasets
- The reduced dataset offered better efficiency with minimal performance loss
- PCA effectively captured the global structure of the digit data

Accuracy comparison results are saved in:

---

## 📁 Project Structure
```
AIML Task-13/
│
├── src/
│ └── pca_digits.py
├── notebooks/
│ └── pca_exploration.ipynb
├── outputs/
│ ├── figures/
│ │ ├── explained_variance.png
│ │ ├── cumulative_variance.png
│ │ └── pca_2d_scatter.png
│ │
│ └── metrics/
│ └── accuracy_comparison.txt
│
├── README.md
├── Report.txt
└── .gitignore
```

---

## 🧠 Key Learnings
- PCA helps reduce high-dimensional data while preserving important information
- Feature scaling is critical before applying PCA
- Explained variance is essential for selecting optimal components
- Dimensionality reduction can improve efficiency with minimal impact on accuracy
- PCA is unsupervised but still reveals meaningful data structure

---

## ✅ Conclusion
This task provided hands-on experience with PCA and demonstrated how dimensionality reduction can be effectively combined with machine learning models. The experiment highlighted the importance of variance analysis, informed decision-making, and proper preprocessing in building efficient and interpretable ML pipelines.

---
