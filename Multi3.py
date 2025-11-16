import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression as LR
import pickle
import warnings

warnings.filterwarnings("ignore")

# Multi Regression Model

df = pd.read_csv("Multi.csv")

# print(df)

x = df[['area', 'bedrooms', 'age']]
y = df['price']

# print(x)
# print(y)

from sklearn.linear_model import LinearRegression as LR

model = LR()
model.fit(x, y)
area = int(input("Enter the area: "))
bedrooms = int(input("Enter no. of Bedrooms: "))
age = int(input("Enter the age: "))

value = model.predict([[area, bedrooms, age]])[0]

print("Price is", value)

pickle.dump(model, open("housePrice.pkl", "wb"))
