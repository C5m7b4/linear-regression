import numpy as np

class LinearRegression:
    def __init__(self):
        self.slope_ = None
        self.intercept_ = None

    def fit(self, X, y):
        """
        Fit a simple linear regression (1D).
        X: shape (n_samples,) or (n_samples, 1)
        y: shape (n_samples,)
        """
        X = np.array(X).reshape(-1) # make sure we have a 1D array
        y = np.array(y).reshape(-1)
        
        # Means
        x_mean = X.mean()
        y_mean = y.mean()
        
        # Calculate slope (beta1)
        num = ((X - x_mean) * (y - y_mean)).sum()
        den = ((X - x_mean) ** 2).sum()
        self.slope_ = num / den
        
        # Calculate intercept (beta0)
        self.intercept_ = y_mean - self.slope_ * x_mean
        return self

    def predict(self, X):
        X = np.array(X).reshape(-1)
        return self.intercept_ + self.slope_ * X