import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import joblib
# Train script for Telco Churn (lightweight logistic regression)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.loc[df['TotalCharges'].isna(), 'TotalCharges'] = df.loc[df['TotalCharges'].isna(), 'MonthlyCharges'] * df.loc[df['TotalCharges'].isna(), 'tenure']
df_model = df.drop(columns=['customerID']).copy()
df_model['Churn'] = df_model['Churn'].map({'Yes':1,'No':0})

X = df_model.drop(columns=['Churn'])
y = df_model['Churn']

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

num_transformer = Pipeline([('scaler', StandardScaler())])
cat_transformer = OneHotEncoder(handle_unknown='ignore', sparse=False)

preprocessor = ColumnTransformer([('num', num_transformer, num_cols),
                                  ('cat', cat_transformer, cat_cols)])

pipeline = Pipeline([('preprocessor', preprocessor),
                     ('clf', LogisticRegression(max_iter=1000, solver='lbfgs'))])

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, "customer_churn_model.pkl", compress=3)
print("Saved customer_churn_model.pkl")