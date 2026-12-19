import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

heart_data = pd.read_csv("heart.csv")

heart_data['target'].value_counts()

X = heart_data.drop(columns='target', axis=1)
Y = heart_data['target']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, stratify=Y, random_state=2)

model = LogisticRegression()

model = LogisticRegression(max_iter=1030) 
model.fit(X_train, Y_train)

X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)

X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, Y_test)

input_data = (54,0,0,124,266,0,0,109,1,2.2,1,1,3)

input_df = pd.DataFrame([input_data], columns=X.columns)

prediction = model.predict(input_df)

if (prediction[0] == 0):
    print('The person does not have Heart Disease.')
else:
    print('The person has Heart Disease.')
