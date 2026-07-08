# AI-Powered Customer Segmentation & Retail Analytics System

## Project Overview
Retail businesses serve customers with different income levels, ages, and spending patterns. Treating every customer identically can make marketing analysis less effective.

This project uses **K-Means Clustering** to automatically discover meaningful customer segments based on:
- **Age**
- **Annual Income (k$)**
- **Spending Score (1-100)**

The application visualizes clusters, generates data-driven cluster profiles, and provides analytical business insights (without claiming causation or guaranteed behavior).

---

## Objective
Develop an **unsupervised K-Means clustering** model to group customers into meaningful segments based on customer characteristics.

---

## Project Features
- Data validation and cleaning (duplicates, missing values, invalid numeric ranges)
- Feature scaling with **StandardScaler**
- K-Means clustering training with configurable **K** (default **K=5**)
- **Elbow Method** visualization (K=2..10) with inertia chart
- **Silhouette Score** analysis (when mathematically valid)
- Customer analytics dashboard (Plotly, dark theme)
- Customer segmentation dashboard with:
  - Cluster centroids (inverse-transformed back to original scale)
  - Cluster size and percentage distribution
  - Parallel coordinates visualization
  - Stable segment naming derived from cluster statistics
- PCA visualization (dimensionality reduction only for charts)
- Business insights generated from cluster profile statistics
- Customer Segment Predictor (CLI + Streamlit UI)
- Model artifacts saved with **joblib**:
  - `kmeans_model.pkl`
  - `scaler.pkl`
  - `pca_model.pkl`
  - `model_metadata.pkl`

---

## Machine Learning Algorithm: K-Means Clustering
K-Means is an unsupervised algorithm that groups similar data points into clusters by minimizing within-cluster squared distances.

**Goal:** minimize within-cluster sum of squares:
\[
J = \sum \sum ||x_i - \mu_j||^2
\]
- \(x_i\) = customer data point
- \(\mu_j\) = cluster centroid
- \(K\) = number of customer clusters

---

## Dataset
**Required file:** `data/Mall_Customers.csv`

The Mall Customer Dataset typically contains:
- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

### Dataset Features (used for clustering)
- Age
- Annual Income (k$) → UI label: **Annual Income**
- Spending Score (1-100) → UI label: **Spending Score**

**Rules**
- `CustomerID` is used only as an identifier and **must NOT** be used for clustering.
- `Gender` is used for demographic analysis, not for clustering features.

> Note: The Mall Customer Dataset must be placed at `data/Mall_Customers.csv`.

---

## Technology Stack
- Python
- Pandas, NumPy
- Scikit-learn (KMeans, StandardScaler, PCA)
- Joblib (model storage)
- Plotly + Matplotlib (visualization)
- Streamlit (UI)
- Pytest (testing)
- Custom CSS + Dark dashboard theme
- Python logging

---

## Project Architecture
### Data Preprocessing
- Duplicate detection/removal
- Missing values:
  - numerical: median imputation
  - categorical: mode imputation
- Validation:
  - Age > 0
  - Annual Income >= 0
  - Spending Score in [1, 100]
- Invalid values are removed

### Feature Scaling
- StandardScaler fits on training features
- Same scaler is reused during inference

### Elbow Method
- Compare inertia for K = 2..10
- The point where improvement slows down (“elbow”) can suggest a suitable K
- This does **not** guarantee one objectively correct K value

### Silhouette Score
- Measures how well customers fit within their assigned cluster vs other clusters
- Values closer to 1 generally indicate better-separated clusters

### Customer Segmentation
- Customer clusters derived from K-Means
- Segment names are computed dynamically using cluster statistics:
  - relative income
  - relative spending score
  - relative age

### Cluster Profiling
For every cluster the system computes:
- counts and percentages
- averages and medians for Age/Income/Spending Score

### Business Insights
Short strategies are generated from cluster profile statistics (analytical suggestions).

---

## Installation

### Create a virtual environment
```bash
python -m venv .venv
```

### Windows PowerShell activate
```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## Train Model
```bash
python scripts/run_training.py
```

Artifacts are saved to `models/`.

---

## Run Application
```bash
streamlit run src/app/app.py
```

---

## Run Inference (CLI)
```bash
python scripts/run_inference.py --age 25 --income 60 --spending-score 75
```

---

## Run Tests
```bash
pytest
```

---

## Docker Instructions
Build:
```bash
docker build -t customer-segmentation .
```

Run:
```bash
docker run -p 8501:8501 customer-segmentation
```

---

## Model Evaluation
The app includes:
- Elbow chart
- Silhouette comparison
- PCA visualization (2D, for display only)
- Cluster centroid table
- Cluster profile table

---

## Screenshots
(Placeholders)
- Dashboard overview screenshot
- Segmentation dashboard screenshot
- Predictor screenshot

---

## Future Improvements
- Support additional numeric/categorical features if present
- Add model retraining scheduling
- Add drift monitoring for new data inputs
- Add explanations per cluster using feature contributions

---

## Author
SkillCraft Technology ML Task Project
"# customer-segmentation-k-array" 
