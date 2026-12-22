import numpy as np

from linear_regression import LinearRegression

x = np.array([[1],[2],[3],[4],[5]])
y = np.array([3,5,7,9,11])

model = LinearRegression()

model.fit(x,y)

print("Weights : ",model.weights)
print("Bias :",model.bias)
print("Predictions:",model.predict(x))
