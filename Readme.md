# Assignment 4 – Fraud Detection with Gaussian Mixture Models (GMM)

## 📌 Overview
This project addresses the **credit card fraud detection problem**, a highly imbalanced classification task where fraudulent transactions make up less than 0.2% of the dataset.  
The focus is on comparing a **baseline Logistic Regression model** with a **Gaussian Mixture Model (GMM)-based oversampling strategy** to evaluate improvements in detecting the minority (fraudulent) class.

---

## 📂 Dataset
- **Source**: [Credit Card Fraud Dataset (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- **Size**: 284,807 transactions  
- **Fraud cases**: 492 (~0.17%)  
- **Features**: 30 columns (including `Time`, `Amount`, and PCA-transformed features)  
- **Target**: `Class` (0 = Non-Fraud, 1 = Fraud)  

---

## ⚙️ Workflow
1. **Data Loading and Preprocessing**
   - Standardized `Time` and `Amount` features using `StandardScaler`.
   - Stratified train-test split (80-20) to preserve class imbalance.

2. **Exploratory Data Analysis**
   - Visualized extreme imbalance using bar and pie charts (fraud slice ≈ 0.17%).  
   - Confirmed imbalance in both train and test sets.

3. **Baseline Model**
   - Logistic Regression trained on the **imbalanced dataset**.  
   - Evaluated with Confusion Matrix, Precision, Recall, F1-score, ROC, and PR curves.  
   - **Result**: High Precision (~0.83) but low Recall (~0.64), missing ~36% of frauds.

4. **GMM-Based Oversampling**
   - Fit a **Gaussian Mixture Model** to the minority (fraud) class.  
   - Optimal number of components selected using **AIC and BIC**.  
   - Generated synthetic fraud samples from the fitted GMM.  
   - Created a **balanced training set** by combining original data with synthetic samples.

5. **Evaluation**
   - Compared Baseline vs GMM-oversampled models on the **original imbalanced test set**.  
   - Metrics used: Confusion Matrix, Precision, Recall, F1-score, ROC, and Precision–Recall curves.  

---

## 📊 Results

| Model                  | Precision | Recall  | F1-Score |
|-------------------------|-----------|---------|----------|
| **Baseline**            | 0.829     | 0.643   | 0.724    |
| **GMM Oversampling**    | 0.083     | 0.908   | 0.152    |
| **Hybrid (CBU + GMM)**  | 0.021     | 0.898   | 0.042    |

- **Baseline**: Reliable precision but misses many frauds (false negatives).  
- **GMM Oversampling**: Very high recall, but precision drops sharply (many false alarms).  
- **Hybrid (CBU + GMM)**: Maximizes recall but precision too low for real-world use.  

---

## ✅ Conclusion
- GMM-based augmentation **succeeds in boosting recall**, making the classifier much more sensitive to fraud detection.  
- However, the extreme drop in precision highlights the **Precision–Recall trade-off**.  
- For practical deployment, additional techniques (threshold tuning, cost-sensitive learning, ensemble methods) are required to balance recall and precision.  

**Key Takeaway**: GMM-based oversampling is promising for handling imbalance, but further refinement is necessary before real-world deployment in fraud detection systems.