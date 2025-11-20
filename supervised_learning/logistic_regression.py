import numpy as np

from deep_learning.activation_functions import Sigmoid

class LogisticRegression:
    def __init__(self, n_iters: int = 100, learning_rate: float = 0.001):
        """
        Logistic Regression
        :param n_iters:
        :param learning_rate:
        """
        self.n_iters = n_iters
        self.learning_rate = learning_rate
        self.sigmoid = Sigmoid()

        self.weights = None
        self.loss_history = None
        self.grad_history = None

    def _initialize_weights(self, num_features: int) -> None:
        boundary = 1 / np.sqrt(num_features)
        self.weights = np.random.uniform(
            low=-boundary, high=boundary, size=(num_features,)
        )

    def _binary_cross_entropy(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float | np.floating:
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self._initialize_weights(n_features)
        loss_history = []
        grad_history = []

        # Main iteration loop
        for _ in range(self.n_iters):
            y_pred = self.sigmoid.value(X.dot(self.weights))
            loss = self._binary_cross_entropy(y, y_pred)
            loss_history.append(loss)
            grad = 1 / n_samples * X.T.dot(y_pred - y)
            grad_history.append(grad)
            self.weights -= self.learning_rate * grad

        self.loss_history = loss_history
        self.grad_history = grad_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_pred = self.sigmoid.value(X.dot(self.weights))
        y_pred = np.round(y_pred).astype(int)
        return y_pred
