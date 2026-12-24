
import numpy as np

class PolynomialRegression:

    def __init__(self, degree=2, lr=0.00001, iterations=100000):
        self.degree = degree
        self.lr = lr
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def transform(self, x):
        x = np.asarray(x)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        x_poly = x.copy()

        for i in range(2, self.degree + 1):
            x_poly = np.concatenate((x_poly, x**i), axis=1)

        return x_poly

    def predict(self, x):
        x_poly = self.transform(x)
        return np.dot(x_poly, self.weights) + self.bias

    def compute_cost(self, x, y):
        y = np.asarray(y).reshape(-1)
        m = len(y)

        y_pred = self.predict(x)
        error = y_pred - y

        cost = np.sum(error**2) / (2 * m)

        return cost

    def compute_gradients(self, x, y):
        y = np.asarray(y).reshape(-1)
        m = len(y)

        x_poly = self.transform(x)
        y_pred = self.predict(x)

        error = y_pred - y

        dw = (1/m) * np.dot(x_poly.T, error)
        db = (1/m) * np.sum(error)

        return dw, db

    def fit(self, x, y):
        y = np.asarray(y).reshape(-1)

        x_poly = self.transform(x)
        m, n = x_poly.shape

        self.weights = np.zeros(n)
        self.bias = 0

        for i in range(self.iterations):
            dw, db = self.compute_gradients(x, y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

