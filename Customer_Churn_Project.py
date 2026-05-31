# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix

# 2. LOAD DATA
df = pd.read_excel("Telco_customer_churn.xlsx")

# IMPORTANT FIX (avoids hidden space issues)
df.columns = df.columns.str.strip()

# 3. BASIC INFO
print(df.shape)
print(df.info())

# 4. EDA (ONLY GRAPH YOU NEED)
sns.countplot(x='Churn Label', data=df)
plt.title("Churn Distribution")
plt.show(block=False)
plt.pause(1)
plt.close()

print("Graph 1 done")

# 5. SAFE CLEANING
df = df.drop(['CustomerID', 'Churn Label', 'Churn Reason'], axis=1, errors='ignore')

# 6. TARGET
y = df['Churn Value']

# 7. ENCODING
df = pd.get_dummies(df, drop_first=True)

# 8. FEATURES
X = df.drop('Churn Value', axis=1)

# 9. SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 10. LOGISTIC REGRESSION
lr = LogisticRegression(max_iter=2000, class_weight='balanced')
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

# 11. RANDOM FOREST
rf = RandomForestClassifier(n_estimators=20, random_state=32)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

# 12. EVALUATION
print("\n=== LOGISTIC REGRESSION ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_lr))

print("\n=== RANDOM FOREST ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_rf))

# 13. CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred_rf)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
plt.close()

print("PROJECT COMPLETED SUCCESSFULLY")


