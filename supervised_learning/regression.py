import numpy as np

from utils.data_operation import mean_squared_error, polynomial_features, normalize


class L1Regularization:
    """
    Implements the L1 regularization term
    alpha * ||w||_1
    """

    def __init__(self, alpha: float) -> None:
        """
        Initializes the L1 regularization class
        :param alpha: the regularization factor
        """
        self.alpha = alpha

    def __call__(self, w: np.ndarray) -> np.floating:
        """
        Computes the value of the L1 regularization term
        :param w: Current weight vector
        """
        return self.alpha * np.linalg.norm(w, ord=1)

    def grad(self, w: np.ndarray) -> np.ndarray:
        """
        Computes the gradient of the L1 regularization term
        :param w: Current weight vector
        """
        return self.alpha * np.sign(w)


class L2Regularization:
    """
    Implements the L2 regularization term
    1/2 * alpha * ||w||_2
    """

    def __init__(self, alpha: float) -> None:
        """
        Initializes the L2 regularization class
        :param alpha: the regularization factor
        """
        self.alpha = alpha

    def __call__(self, w: np.ndarray) -> np.floating:
        """
        Computes the value of the L2 regularization term
        :param w: Current weight vector
        """
        return 1/2 * self.alpha * w.T.dot(w)

    def grad(self, w: np.ndarray) -> np.ndarray:
        """
        Computes the gradient of the L2 regularization term
        :param w: Current weight vector
        """
        return self.alpha * w


class L1L2Regularization:
    """
    Implements the mixed L1 L2 regularization term
    alpha * (l1_ratio * ||w||_1 + 1/2 * (1-l1_ratio) * ||w||_2))
    1/2 * alpha * ||w||_2
    """

    def __init__(self, alpha: float, l1_ratio) -> None:
        """
        Initializes the regularization class
        :param alpha: the regularization factor
        :param l1_ratio: L1 regularization ratio
        """
        self.alpha = alpha
        self.l1_ratio = l1_ratio

    def __call__(self, w: np.ndarray) -> np.floating:
        """
        Computes the value of the mixed regularization term
        :param w: Current weight vector
        """
        l1_term = self.l1_ratio * self.alpha * np.linalg.norm(w, ord=1)
        l2_term = (1 - self.l1_ratio) * 0.5 * self.alpha * w.T.dot(w)
        return l1_term + l2_term

    def grad(self, w: np.ndarray) -> np.ndarray:
        """
        Computes the gradient of the mixed regularization term
        :param w: Current weight vector
        """
        l1_grad = self.l1_ratio * np.sign(w)
        l2_grad = (1 - self.l1_ratio) * w
        return self.alpha * (l1_grad + l2_grad)


class Regression(object):
    """
    The basic regression class
    Loss = MSE(y-w^Tx) + regularization_term
    The bias term must be added outside the class if needed
    """

    def __init__(self, num_iters: int, learning_rate: float) -> None:
        self.num_iters = num_iters
        self.learning_rate = learning_rate

        # Properties to be dynamically assigned
        self.regularization = None
        self.weights = None

        self.loss_history = None
        self.grad_history = None

    def _initialize_weights(self, num_features: int) -> None:
        boundary = 1 / np.sqrt(num_features)
        self.weights = np.random.uniform(
            low=-boundary, high=boundary, size=(num_features,)
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the regression model
        :param X: Samples
        :param y: Labels
        """
        if self.regularization is None:
            raise ValueError("Self.regularization must be assigned")
        self._initialize_weights(X.shape[1])
        num_samples = X.shape[0]

        # Store fitting history
        loss_history = []
        grad_history = []

        # Main iteration logic
        for _ in range(self.num_iters):
            y_pred = np.dot(X, self.weights)
            # Calculate loss
            mse = mean_squared_error(y, y_pred)
            regularization_term = self.regularization(self.weights)
            loss = mse + regularization_term
            loss_history.append(loss)

            # Calculate gradient
            error = y - y_pred
            mse_grad = -2 / num_samples * X.T.dot(error)
            regularization_grad = self.regularization.grad(self.weights)
            grad = mse_grad + regularization_grad
            grad_history.append(grad)

            # Update weight vector
            self.weights = self.weights - self.learning_rate * grad

        # Record loss history and gradient history
        self.loss_history = loss_history
        self.grad_history = grad_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Do prediction after fitting
        :param X: Samples
        :return: predicted values
        """
        if self.weights is None:
            raise RuntimeError("No weight vector found, must fit before predicting")
        y_pred = np.dot(X, self.weights)
        return y_pred


class LinearRegression(Regression):
    def __init__(self, num_iters: int = 100, learning_rate: float = 0.001) -> None:
        """
        Linear regression initialization
        :param num_iters: The number of iterations needed to train the model
        :param learning_rate: The learning rate
        """
        super().__init__(num_iters, learning_rate)
        self.regularization = lambda x: 0
        self.regularization.grad = lambda x: 0


class PolynomialLinearRegression(Regression):
    def __init__(
        self, degree: int = 2, num_iters: int = 100, learning_rate: float = 0.001
    ) -> None:
        """
        Polynomial regression initialization
        :param degree: The degree
        :param num_iters: The number of iterations needed to train the model
        :param learning_rate: The learning rate
        """
        super().__init__(num_iters, learning_rate)
        self.regularization = lambda x: 0
        self.regularization.grad = lambda x: 0
        self.degree = degree


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = polynomial_features(X, degree=self.degree)
        super().fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = polynomial_features(X, degree=self.degree)
        return super().predict(X)


class PolynomialLassoRegression(Regression):
    def __init__(
        self,
        degree: int,
        regularization_factor,
        num_iters: int = 100,
        learning_rate: float = 0.001,
    ) -> None:
        super().__init__(num_iters, learning_rate)
        self.degree = degree
        self.regularization = L1Regularization(regularization_factor)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = normalize(polynomial_features(X, degree=self.degree))
        super().fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = normalize(polynomial_features(X, degree=self.degree))
        return super().predict(X)


class PolynomialRidgeRegression(Regression):
    def __init__(
        self,
        degree: int,
        regularization_factor: float,
        num_iters: int = 100,
        learning_rate: float = 0.001,
    ) -> None:
        super().__init__(num_iters, learning_rate)
        self.degree = degree
        self.regularization = L2Regularization(regularization_factor)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = normalize(polynomial_features(X, degree=self.degree))
        super().fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = normalize(polynomial_features(X, degree=self.degree))
        return super().predict(X)


class PolynomialElasticNetRegression(Regression):
    def __init__(
        self,
        degree: int,
        regularization_factor: float,
        l1_ratio: float,
        num_iters: int = 100,
        learning_rate: float = 0.001,
    ) -> None:
        super().__init__(num_iters, learning_rate)
        self.degree = degree
        self.regularization = L1L2Regularization(regularization_factor, l1_ratio)


    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = normalize(polynomial_features(X, degree=self.degree))
        super().fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = normalize(polynomial_features(X, degree=self.degree))
        return super().predict(X)
