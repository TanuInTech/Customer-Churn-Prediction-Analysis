import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
#Load Dataset
df = pd.read_csv(r"C:\Users\tanup\Downloads\WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Dataset Shape:", df.shape)
print(df.head())
#Data cleaning
##Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
#Fill missing values
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
#Encode Target Variable
df['Churn'] = df['Churn'].map({'Yes':1, 'No': 0})
#Feature Engineering
df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'] + 1)
#Encode Categorical Columns
cat_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

#Split Data
x = df.drop('Churn', axis=1)
y = df['Churn']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
#Scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
#Models
## Logistic Regression
lr = LogisticRegression()
lr.fit(x_train, y_train)
y_pred_lr = lr.predict(x_test)
print("\n Logistic Regression")
print(classification_report(y_test, y_pred_lr))
#Random Forest
rf = RandomForestClassifier(n_estimators=100)
rf.fit(x_train, y_train)
y_pred_rf = rf.predict(x_test)
print("\n  Random Forest")
print(classification_report(y_test, y_pred_rf))
#XGBoost
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(x_train, y_train)
y_pred_xgb = xgb.predict(x_test)
print("\n  XGBoost")
print(classification_report(y_test, y_pred_xgb))
#ROC - AUC Score
print("\nROC-AUC Scores:")
print("LR:", roc_auc_score(y_test, lr.predict_proba(x_test)[:,1]))
print("RF:", roc_auc_score(y_test, rf.predict_proba(x_test)[:,1]))
print("XGB:", roc_auc_score(y_test, xgb.predict_proba(x_test)[:,1]))
#Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred_xgb)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (XGBoost)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
#Contract vs Churn
sns.countplot(x='Contract', hue='Churn', data=df)
plt.show()    
#Monthly charges vs Churn
sns.histplot(data=df, x='MonthlyCharges', hue='Churn', kde=True)
plt.show()
#Tenure vs Churn
sns.boxplot(x='Churn', y='tenure', data=df)
plt.show()


