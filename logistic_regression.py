
import numpy as np

class LogisticRegression:

    def __init__(self, lr=0.001, iterations=10000):
        self.lr = lr
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        g = 1 / (1 + np.exp(-z))
        return g

    def predict_probability(self, x):
        z = np.dot(x, self.weights) + self.bias
        return self.sigmoid(z)

    def predict(self, x):
        probability = self.predict_probability(x)
        return (probability >= 0.5).astype(int)

    def compute_cost(self, x, y):
        m = len(y)

        y_pred = self.predict_probability(x)

        cost = -(1/m) * np.sum(
            y * np.log(y_pred) +
            (1-y) * np.log(1-y_pred)
        )

        return cost

    def compute_gradients(self, x, y):
        m = len(y)

        y_pred = self.predict_probability(x)
        error = y_pred - y

        dw = (1/m) * np.dot(x.T, error)
        db = (1/m) * np.sum(error)

        return dw, db

    def fit(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y).reshape(-1)

        m, n = x.shape

        self.weights = np.zeros(n)
        self.bias = 0.0

        for i in range(self.iterations):

            dw, db = self.compute_gradients(x, y)

            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

        return self




