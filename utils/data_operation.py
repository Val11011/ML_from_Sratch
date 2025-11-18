from itertools import combinations_with_replacement

import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.floating:
    """
    Calculate mean squared error for some predictions.
    :param y_true: The true labels.
    :param y_pred: The predictions.
    :return: The mean squared error.
    """
    return np.mean((y_true - y_pred) ** 2)


def normalize(X: np.ndarray, axis: int = -1, order: int = 2) -> np.ndarray:
    """
    Normalize the input data, so that all features have the same scale.
    x_ij = x_ij / (|x_1j| + |x_2j| + |x_3j| + ...)
    every feature will have a scale of [-1/N, 1/N]( some value might be outside the range),
    where N is the number of samples
    :param X: The data to normalize.
    :param axis: The axis along which to normalize.
    :param order: The order of the norm
    :return: A normalized data.
    """
    denominator = np.atleast_1d(np.linalg.norm(X, ord=order, axis=axis))
    # To avoid zero division error
    denominator[denominator == 0] = 1
    return X / np.expand_dims(denominator, axis=axis)


def polynomial_features(X: np.ndarray, degree: int) -> np.ndarray:
    """
    Generate polynomial features given input data.
    （1, x_0, x_1, ..., x_n, x_0*x_0, x_0*x_1, ......）
    :param X: Base data
    :param degree: What degree the polynomial is.
    :return: Generated polynomial features.
    """
    n_samples, n_features = X.shape

    # Get all possible combination of feature product
    combs = [
        combinations_with_replacement(range(n_features), i)
        for i in range(0, degree + 1)
    ]
    flat_combs = [item for sublist in combs for item in sublist]

    # Get the numpy array to store new features in
    n_output_features = len(flat_combs)
    X_new = np.empty((n_samples, n_output_features), dtype=X.dtype)

    # Iterate through each combination and store the product
    for i, comb in enumerate(combs):
        X_new[:, i] = np.prod(X[comb], axis=1)

    return X_new

class DistanceMetrics:
    """
    A class containing some distance metrics functions.
    """
    @staticmethod
    def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float | np.floating:
        """
        Calculate the Euclidean distance between 1-to-1 or 1-to-many cases.
        - If x and y are both 1D arrays, returns a scaler.
        - If x is a 1D array and y is a 2D array, returns a 1D array
        """
        x = np.asarray(x)
        y = np.asarray(y)

        diff = x - y
        # the diff is 1d means both arrays are 1d
        if diff.ndim == 1:
            return np.linalg.norm(diff)
        # The diff is 2d means at least one array is 2d, need to specify axis
        elif diff.ndim == 2:
            return np.linalg.norm(diff, axis=1)
        else:
            raise ValueError("Input array must be two 1D arrays or a 1D array and 1 2D array.")

    @staticmethod
    def manhattan_distance(x: np.ndarray, y: np.ndarray) -> float | np.floating:
        """
        Calculate the Manhattan distance between 1-to-1 or 1-to-many cases.
        - If x and y are both 1D arrays, returns a scaler.
        - If x is a 1D array and y is a 2D array, returns a 1D array
        """
        x = np.asarray(x)
        y = np.asarray(y)

        diff = x - y
        # the diff is 1d means both arrays are 1d
        if diff.ndim == 1:
            return np.linalg.norm(diff, ord=1)
        # The diff is 2d means at least one array is 2d, need to specify axis
        elif diff.ndim == 2:
            return np.linalg.norm(diff, ord=1, axis=1)
        else:
            raise ValueError("Input array must be two 1D arrays or a 1D array and 1 2D array.")

    @staticmethod
    def cosine_similarity(x: np.ndarray, y: np.ndarray) -> float | np.floating:
        """
        Calculate the cosine similarity between 1-to-1 or 1-to-many cases.
        - If x and y are both 1D arrays, returns a scaler.
        - If x is a 1D array and y is a 2D array, returns a 1D array
        """
        x = np.asarray(x)
        y = np.asarray(y)
        eps = 1e-15

        # 1-to-1 calculation
        if x.ndim == 1 and y.ndim == 1:
            numerator = np.sum(x * y)
            denominator = np.linalg.norm(x) * np.linalg.norm(y) + eps
            return numerator / denominator
        elif x.ndim == 2 and y.ndim == 1:
            matrix = x
            vector = y
        elif x.ndim == 1 and y.ndim == 2:
            matrix = y
            vector = x
        else:
            raise ValueError("Input array must be two 1D arrays or a 1D array and 1 2D array.")

        numerator = np.sum(matrix * vector, axis=1)
        denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector) + eps
        return numerator / denominator


    @staticmethod
    def cosine_distance(x: np.ndarray, y: np.ndarray) -> float | np.floating:
        """
        Calculate the cosine distance between 1-to-1 or 1-to-many cases.
        - If x and y are both 1D arrays, returns a scaler.
        - If x is a 1D array and y is a 2D array, returns a 1D array
        The cosine distance is defined as 1 - the cosine similarity between vectors.
        """
        x = np.asarray(x)
        y = np.asarray(y)

        similarity = DistanceMetrics.cosine_similarity(x, y)
        return 1 - similarity