import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix , classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
warnings.filterwarnings('ignore')

# Loading Titanic DataSet
df = sns.load_dataset("titanic")

# Head
print(df.head())

# Columns
print(df.columns)

# Null Values
print(df.isnull())

# Info
print(df.info())

# Dropping Not Important Columns
df.drop(["deck", "embark_town", "alive", "class", "who", "adult_male"], axis=1, inplace=True)

# Info
print(df.info())

# Filling Null Values
df["age"].fillna(df["age"].mean(), inplace=True)

# Dropping Null Values, It will just remove the rows where the null values exists.
df.dropna(subset=["embarked"], inplace=True)

# Label Encoding on Just Sex and Embraked
le = LabelEncoder()

df['sex'] = le.fit_transform(df['sex'])
df['embarked'] = le.fit_transform(df['embarked'])

df = df.astype(int)

# Head
print(df.head())

# Dropping our output prediction column
X = df.drop("survived", axis=1)
y = df["survived"]


# Model training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Applying Logistic Regression
model = LogisticRegression()

model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)
print("Model Prediction \n", y_pred) 
print(y_test)


# Evaluation of Model
# Using Confusion Matrix

# Accuracy Score
print(accuracy_score(y_test,y_pred))

# Confusion Matrix
print(confusion_matrix(y_test, y_pred)) # Confusion matrix tells us type 1 and type 2 error.

# Classification Report: In Classification report i will get everything Accuracy, Percision, Recall, and F1 Score.
print(classification_report(y_test, y_pred))



# KNN, when you are using knn you have to do Feature Scalling First.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)

# Applying KNN
knn_model = KNeighborsClassifier(n_neighbors= 5)
knn_model.fit(X_train_scaled, y_train)

y_pred_knn = knn_model.predict(X_test_scaled)
print("Y prediction Knn \n", y_pred_knn)

print(accuracy_score(y_test,y_pred_knn))
print(confusion_matrix(y_test,y_pred_knn))  # Confusion matrix tells us type 1 and type 2 error.
print(print(classification_report(y_test,y_pred_knn)))



# Naive Bayes Theorem
model_NB = GaussianNB()
model_NB.fit(X_train, y_train)

y_pred_NB = model_NB.predict(X_test)
print("Naive Bayes Prediction \n", y_pred_NB)

print(accuracy_score(y_test,y_pred_NB))
print(confusion_matrix(y_test,y_pred_NB))
print(print(classification_report(y_test,y_pred_NB)))



# Decision Tree
model_DT = DecisionTreeClassifier(random_state= 42)

# applying Decision Tree 
model_DT.fit(X_train_scaled, y_train)

y_pred_DT = model_DT.predict(X_test_scaled)
print("Decision Tree Prediction \n", y_pred_DT)

print(accuracy_score(y_test,y_pred_DT))
print(confusion_matrix(y_test,y_pred_DT))
print(print(classification_report(y_test,y_pred_DT)))



# SVM (Support Vecotr Machine)
model_Svm = SVC(kerner = 'linear')

# fitting Data
model_Svm.fit(X_test_scaled, y_train)

# model pridiction
y_pred_svc = model_Svm.predict(X_test_scaled)
print("Y Prediciton SVC \n", y_pred_svc)

# Accuracy Scores
print(accuracy_score(y_test,y_pred_svc))
print(confusion_matrix(y_test,y_pred_svc))
print(print(classification_report(y_test,y_pred_svc)))
