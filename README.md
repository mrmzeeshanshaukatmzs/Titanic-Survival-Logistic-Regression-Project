Titanic Survival Prediction Using Machine Learning

This project aims to predict the survival status of passengers aboard the Titanic using machine learning models. The Titanic dataset, available via the Seaborn library, includes various features like age, sex, class, fare, and embarkation port, which are used to determine whether a passenger survived or not.

Steps Involved:

Data Loading & Preprocessing:

The Titanic dataset is loaded using Seaborn’s load_dataset() function.

Initial exploration of the dataset includes displaying the first few rows, checking columns, identifying missing values, and understanding data types using head(), columns, info(), and isnull().

Irrelevant columns (deck, embark_town, alive, class, who, adult_male) are dropped for simplicity and to avoid noise.

Missing values in the "age" column are filled with the mean, while rows with missing values in the "embarked" column are dropped.

Data Transformation:

Label Encoding is applied to categorical features like "sex" and "embarked", converting them into numeric form to be used in machine learning models.

Data type conversion to integer is performed to ensure compatibility with models.

Feature Engineering:

X (Features): All columns except the target variable "survived".

y (Target): The "survived" column.

Model Training & Evaluation:

The data is split into training (80%) and testing (20%) sets using train_test_split.

Multiple machine learning models are trained to predict survival, including:

Logistic Regression: A simple linear model for binary classification.

K-Nearest Neighbors (KNN): A non-parametric model, where feature scaling is performed using StandardScaler to improve performance.

Naive Bayes: A probabilistic classifier based on Bayes' theorem.

Decision Tree: A tree-based model that makes decisions based on feature values.

Support Vector Machine (SVM): A linear kernel model used for classification.

Model Evaluation:

Performance of each model is evaluated using:

Accuracy Score: Measures the proportion of correct predictions.

Confusion Matrix: Analyzes true positive, true negative, false positive, and false negative predictions.

Classification Report: Includes Precision, Recall, F1-Score, and Accuracy, providing a detailed overview of model performance.

Key Observations:

The Logistic Regression model provides a good baseline for predictions.

KNN performance is improved significantly by feature scaling.

Decision Trees and Naive Bayes models give comparable results, but may be sensitive to feature relationships.

SVM provides strong performance with a linear kernel.