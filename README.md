# Different Regression Models on Abalone Dataset

A comprehensive machine learning project implementing various regression, classification, and clustering algorithms from scratch using NumPy on the Abalone dataset.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models Implemented](#models-implemented)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [Results](#results)
- [Contact](#contact)

## Overview

This project demonstrates the implementation of fundamental machine learning algorithms without relying on high-level libraries like scikit-learn's built-in models. All algorithms are implemented from scratch using NumPy, providing deep insights into how these models work under the hood.

The project includes:
- **Regression models** for predicting the age of abalones
- **Classification models** for categorizing abalones into age groups
- **Clustering analysis** to discover natural groupings in the data
- **Feature engineering** including one-hot encoding and polynomial features

## Dataset

**Abalone Dataset** (`DataSet.txt`)
- **Samples**: 4,177 instances
- **Features**: 9 attributes
  - `sex`: Gender (M=Male, F=Female, I=Infant)
  - `length`: Longest shell measurement (mm)
  - `diameter`: Perpendicular to length (mm)
  - `height`: With meat in shell (mm)
  - `whole_weight`: Whole abalone weight (grams)
  - `shucked_weight`: Weight of meat (grams)
  - `viscera_weight`: Gut weight after bleeding (grams)
  - `shell_weight`: After being dried (grams)
  - `rings`: Number of rings (Target variable - Age = Rings + 1.5)

## Models Implemented

### Regression Models
1. **Simple Linear Regression**: Single feature prediction
2. **Multiple Linear Regression**: Multi-feature prediction with Ridge regularization
3. **Polynomial Regression**: 2nd degree polynomial features
4. **Basis Function Models**: Polynomial basis with Ridge regularization

### Classification Models
1. **K-Nearest Neighbors (KNN)**: Distance-based classification
2. **Decision Tree**: CART algorithm with Gini index

### Clustering
1. **K-Means Clustering**: Unsupervised grouping with elbow method
2. **Principal Component Analysis (PCA)**: Dimensionality reduction for visualization

## Project Structure

```
different_regression_models/
│
├── DataSet.txt                    # Abalone dataset
├── ML-02.pdf                      # Project documentation
├── README.md                      # This file
│
├── azad_ml.ipynb                  # Linear & polynomial regression
├── azad_ml_hw2.ipynb              # KNN & Decision Tree classification
│
├── final/
│   ├── azad_ml_1hot.ipynb        # Regression with one-hot encoding
│   ├── azad_ml_hw2.ipynb         # Classification models
│   ├── azad_ml_hw3.ipynb         # K-Means clustering
│   │
│   └── new/
│       └── NEW_ML_HW2 (2).ipynb  # Optimized classification
│
└── new/
    ├── azad_ml.ipynb             # Alternative implementations
    └── azad_ml_hw3.ipynb         # Clustering analysis
```

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn (only for preprocessing utilities like StandardScaler and PCA)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/akhavansafaei/different_regression_models.git
cd different_regression_models
```

2. Install required packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

## Usage

### Running Regression Models

Open `azad_ml.ipynb` or `final/azad_ml_1hot.ipynb`:

```python
import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv('DataSet.txt', header=None,
                   names=['sex', 'length', 'diameter', 'height',
                          'whole_weight', 'shucked_weight',
                          'ciscera_weight', 'shell_weight', 'rings'])

# Apply one-hot encoding for categorical features
data = pd.get_dummies(data, columns=['sex'], prefix='sex')

# Prepare features and target
X = data.drop('rings', axis=1).values
y = data['rings'].values

# Train model (example with linear regression)
intercept, coefficients = linear_regression(X, y)
```

### Running Classification Models

Open `azad_ml_hw2.ipynb` or `final/new/NEW_ML_HW2 (2).ipynb`:

```python
# Convert rings to classes
df['rings'] = pd.cut(df['rings'], bins=[0, 10, 20, 30],
                     labels=[0, 1, 2]).astype(int)

# Split data
split_point = int(0.7 * len(df))
train_df = df.iloc[:split_point]
test_df = df.iloc[split_point:]

# KNN Classification
knn = KNN(k=5)
knn.fit(X_train, y_train)
predictions = knn.predict(X_test)
accuracy = knn.evaluate_accuracy(X_test, y_test)
print(f"KNN Accuracy: {accuracy * 100:.2f}%")

# Decision Tree Classification
dt = DecisionTree(max_depth=5, min_size=10)
dt.fit(train_df.values)
dt_predictions = dt.predict(X_test)
dt_accuracy = dt.evaluate_accuracy(X_test, y_test)
print(f"Decision Tree Accuracy: {dt_accuracy * 100:.2f}%")
```

### Running Clustering Analysis

Open `final/azad_ml_hw3.ipynb`:

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
data['cluster'] = kmeans.fit_predict(scaled_features)

# Analyze correlation
correlation = data['rings'].corr(data['cluster'])
print(f"Correlation between rings and cluster: {correlation}")
```

## Model Details

### 1. Linear Regression
- **Method**: Normal equation with Ridge regularization
- **Formula**: `θ = (X^T X + αI)^-1 X^T y`
- **Features**: Handles multicollinearity with regularization parameter α

### 2. Polynomial Regression
- **Degree**: 2 (quadratic)
- **Features**: Automatically generates polynomial features up to degree 2
- **Regularization**: Ridge regression to prevent overfitting

### 3. K-Nearest Neighbors
- **Distance Metric**: Euclidean distance
- **Voting**: Majority voting for classification
- **Accuracy**: ~75% on test set (k=5)

### 4. Decision Tree
- **Algorithm**: CART (Classification and Regression Trees)
- **Splitting Criterion**: Gini index
- **Hyperparameters**:
  - `max_depth=5`: Maximum tree depth
  - `min_size=10`: Minimum samples for split
- **Accuracy**: ~72% on test set

### 5. K-Means Clustering
- **Method**: Elbow method for optimal k
- **Optimal clusters**: k=3
- **Correlation with age**: -0.368 (moderate negative correlation)

## Results

### Regression Performance
- **Simple Linear Regression** (length → rings):
  - Intercept: 2.102
  - Slope: 14.946

- **Multiple Linear Regression** (all features):
  - Ridge regularization improves stability
  - Handles multicollinearity effectively

### Classification Performance
| Model | Accuracy | Configuration |
|-------|----------|---------------|
| KNN | 74.96% | k=5 |
| Decision Tree | 72.25% | max_depth=5, min_size=10 |

### Key Insights
1. **Feature Correlations**: High multicollinearity between physical measurements (length, diameter, whole_weight) with correlations > 0.9
2. **Best Predictors**: Shell weight (0.628), diameter (0.575), and height (0.557) show strongest correlation with rings
3. **Sex Impact**: Infants show negative correlation (-0.436) with rings, indicating younger age
4. **Clustering**: K-Means reveals natural groupings related to age, though correlation is moderate

## Implementation Highlights

### Custom Implementations
All models are implemented from scratch without using sklearn's model classes:

```python
# Example: Custom KNN Implementation
class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []
        for x in X:
            distances = [np.linalg.norm(x - x_train)
                        for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = [self.y_train[i] for i in k_indices]
            predictions.append(Counter(k_labels).most_common(1)[0][0])
        return np.array(predictions)
```

## Contact

**Developer**: Akhavan Safaei

- **Phone**: 09211849134
- **Telegram**: @akhavansafaei

## License

This project is open source and available for educational purposes.

## Acknowledgments

- Dataset source: UCI Machine Learning Repository - Abalone Dataset
- Implemented as part of Machine Learning course assignments
- All algorithms coded from scratch for educational purposes
