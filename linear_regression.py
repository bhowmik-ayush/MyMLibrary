import numpy as np

class LinearRegression:

  def __init__(self,lr=0.001,iterations = 10000):
    self.lr = lr
    self.iterations = iterations
    self.weights = None
    self.bias = None

  def predict(self,x):
    return np.dot(x,self.weights) + self.bias

  def compute_cost(self,x,y):
     m = len(y)
     cost = 0
     for i in range(m):
       y_pred = self.predict(x[i])
       f = (y_pred - y[i])**2
       cost += f

    
     return cost/m

  def compute_gradients(self,x,y):
    m = len(y)
    y_pred = self.predict(x)
    error = y_pred - y
    dw = (1/m)*np.dot(x.T,error)
    db = (1/m)*np.sum(error)
    return dw,db

  def fit(self,x,y):
    m,n = x.shape

    self.weights = np.zeros(n)
    self.bias = 0
    for i in range(self.iterations):
      dw,db = self.compute_gradients(self,x,y)
      self.weights = self.weights - self.lr*dw
      self.bias = self.bias - self.lr*db
    return self
