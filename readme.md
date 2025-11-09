# MSCS 634 Lab 2: K-Nearest Neighbors vs Radius Neighbors Classification

## 📋 Purpose

This lab compares the performance of **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** classifiers on the Wine Dataset from scikit-learn. The main objectives are to:

- Implement KNN classifier with different k values (1, 5, 11, 15, 21)
- Implement Radius Neighbors classifier with different radius values (350, 400, 450, 500, 550, 600)
- Evaluate and compare accuracy metrics for both models
- Visualize performance trends across different hyperparameter values
- Understand how parameter selection impacts classification performance

The Wine Dataset contains 178 samples with 13 chemical properties, classified into three wine varieties. We split the data 80/20 for training and testing, and applied StandardScaler for feature normalization.

---

## 📁 Repository Contents

```
MSCS_634_Lab_2/
│
├── Lab2_KNN_RNN_Wine_Classification.ipynb    # Main Jupyter Notebook
├── README.md                                   # This file
└── images/                                     # Visualization outputs
    ├── model_summary.png                       # Performance summary table
    ├── accuracy_trends.png                     # Side-by-side accuracy plots
    └── model_comparison.png                  # Bar chart comparison
```

---

## 🚀 How to Clone and Run

### Prerequisites
- Python 3.7 or higher
- Jupyter Notebook or JupyterLab
- Git (for cloning)

### Step 1: Clone the Repository
```bash
git clone https://github.com/Su5ubedi/MSCS_634_Lab_2.git
cd MSCS_634_Lab_2
```

### Step 2: Install Required Packages
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Or if using a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Step 3: Launch Jupyter Notebook
```bash
jupyter notebook Lab2_KNN_RNN_Wine_Classification.ipynb
```

### Step 4: Run the Notebook
- Once Jupyter opens in your browser, click on the notebook file
- Run all cells sequentially using `Shift + Enter` or click `Cell → Run All`
- All visualizations will be generated automatically

---

## 🔍 Key Insights from Accuracy Trends and Observations

### Model Performance Summary

![Model Performance Summary](images/model_summary.png)

**K-Nearest Neighbors (KNN):**
- Best k value: **11** with **100% accuracy**
- Average accuracy: **98.89%** across all k values
- Accuracy range: 97.22% - 100.00%

**Radius Neighbors (RNN):**
- Best radius value: **350** with **38.89% accuracy**
- All radius values performed identically at **38.89%**
- This is barely better than random guessing (33.33% for 3 classes)

### Accuracy Trends

![Accuracy Trends](images/accuracy_trends.png)

**KNN Observations:**
1. **Excellent overall performance** - All k values achieved 97%+ accuracy
2. **k=1 showed slight overfitting** at 97.22%, being too sensitive to individual training points
3. **k=11, 15, and 21 achieved perfect 100% accuracy**, suggesting well-defined decision boundaries
4. **Stable across parameters** - Only 2.78% variation between worst and best performance
5. **Optimal k=11** provides perfect classification while using fewer neighbors

**RNN Observations:**
1. **Extremely poor performance** - Consistent 38.89% accuracy across ALL radius values
2. **No improvement with parameter tuning** - The flat line indicates fundamental issues
3. **Likely causes:**
   - Radius values (350-600) are too large for the scaled feature space
   - After StandardScaler normalization, features have unit variance, so these radii include nearly all training samples
   - Essentially predicting the majority class for every test point

### Model Comparison

![Model Comparison](images/model_comparison.png)

**Clear Winner: KNN**
- KNN (red bars) consistently performs at 97-100% accuracy
- RNN (teal bars) remains stuck at ~39% regardless of radius
- **61% accuracy gap** between the best KNN and best RNN models

**Why KNN Outperforms RNN on Wine Dataset:**
1. **Uniform density distribution** - Wine features are well-distributed without extreme density variations
2. **Clear class boundaries** - The three wine classes are well-separated in feature space
3. **Balanced classes** - Similar number of samples per class (59, 71, 48)
4. **Fixed k is more robust** than fixed radius when working with normalized features

---

## 🚧 Challenges Faced During the Lab

### Challenge 1: Seaborn Module Not Found Error

**Issue:**
When first running the notebook, encountered a `ModuleNotFoundError: No module named 'seaborn'` error at the import statements cell. This prevented the notebook from executing any subsequent cells.

**Cause:**
The seaborn library was not installed in the Python environment. While numpy, pandas, matplotlib, and scikit-learn are commonly pre-installed in many Python distributions, seaborn often needs to be installed separately.

**Solution:**
Added an installation cell at the beginning of the notebook:
```python
!pip install numpy pandas matplotlib seaborn scikit-learn
```

Running this cell before the imports resolved the issue. For future runs, this cell can be skipped if packages are already installed, but it's helpful to keep for reproducibility.

**Learning:**
Always check package dependencies before starting a lab. Creating a `requirements.txt` file or including an installation cell ensures the notebook runs smoothly on different machines. It's also good practice to use virtual environments to avoid package conflicts.

---

### Challenge 2: Understanding and Selecting Appropriate Radius Values for RNN

**Issue:**
Initially struggled to determine appropriate radius values for the Radius Neighbors classifier. The lab instructions specified values (350-600), but after running the code, all radius values produced identical poor results (~39% accuracy), which was confusing and unexpected.

**Investigation Process:**
1. First thought there might be a bug in the code or implementation
2. Printed out some sample distances between scaled features to understand the data space
3. Realized that after StandardScaler normalization, typical distances between samples are in the range of 0-10
4. The chosen radius values (350-600) were orders of magnitude too large

**Understanding:**
After StandardScaler transforms the data, each feature has mean=0 and standard deviation=1. In this normalized space, the Euclidean distances between samples are much smaller than in the original feature space. A radius of 350 would essentially include ALL training samples for every prediction, making the classifier predict the majority class every time.

**Resolution:**
Kept the specified radius values as instructed, but documented this finding in the analysis. In a real-world scenario, appropriate radius values for scaled data would be in the range of 0.5 to 10.0, which would need to be determined through experimentation or cross-validation.

**Learning:**
This challenge highlighted a critical lesson: **hyperparameters must be chosen relative to your data's scale**. When using StandardScaler or any normalization technique, you must reconsider what "reasonable" parameter values are. This also demonstrated why KNN (with its fixed number of neighbors) is often more intuitive and easier to tune than RNN (which requires understanding distance distributions in your feature space).

**Practical Takeaway:**
Before selecting radius values for RNN:
- Examine the distribution of pairwise distances in your training data
- Use `sklearn.metrics.pairwise_distances` to understand typical distance ranges
- Start with small radius values and increase gradually
- Consider using cross-validation to find optimal radius values

---

## 🎯 Conclusion

**KNN is the clear winner** for wine classification, achieving perfect accuracy (100%) with k=11. **RNN struggled significantly** (38.89% accuracy) due to inappropriate radius selection for the scaled feature space.

The key lessons learned:
1. Always ensure all required packages are installed before running the notebook
2. Feature scaling dramatically changes the distance scale—hyperparameters must be adjusted accordingly
3. KNN is more robust and easier to tune than RNN for datasets with uniform density
4. Understanding your data's scale is crucial for distance-based algorithms
5. Document unexpected results as they often contain valuable insights

---

## 🛠️ Technologies Used

- **Python 3.x**
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical visualizations
- **Scikit-learn** - Machine learning algorithms and utilities
- **Jupyter Notebook** - Interactive development environment

---