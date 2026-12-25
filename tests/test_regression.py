
import numpy as np

from regression.linear_regression import LinearRegression
from regression.polynomial_regression import PolynomialRegression


# Evaluation metrics

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_total == 0:
        raise ValueError("R2 is undefined for constant y_true")

    return 1 - (ss_res / ss_total)


# Dataset

X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([3, 5, 7, 9, 11, 13, 15, 17])


# Train-test split (last 2 samples for testing)

X_train = X[:6]
X_test = X[6:]

y_train = y[:6]
y_test = y[6:]


# Linear Regression

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)


print("LINEAR REGRESSION")
print("Actual:", y_test)
print("Predicted:", linear_pred)
print("MAE:", mae(y_test, linear_pred))
print("MSE:", mse(y_test, linear_pred))
print("R2:", r2_score(y_test, linear_pred))


# Polynomial Regression

poly_model = PolynomialRegression(degree=2)

poly_model.fit(X_train, y_train)

poly_pred = poly_model.predict(X_test)


print("\nPOLYNOMIAL REGRESSION")
print("Actual:", y_test)
print("Predicted:", poly_pred)
print("MAE:", mae(y_test, poly_pred))
print("MSE:", mse(y_test, poly_pred))
print("R2:", r2_score(y_test, poly_pred))

