from abc import ABC, abstractmethod
import warnings

import numpy as np

from utils.data_operation import euclidean_distance


# A base class for KNN
class KNearestNeighborsBase(ABC):
    """
    A Base class for K-Nearest-Neighbors regressor or classifier.
    """

    def __init__(self, k=3, weights: np.ndarray | None = None, vectorize: bool = False):
        self.k = k
        self.weights = weights
        self.epsilon = 1e-15
        self.vectorize = vectorize
        self.X_train = None
        self.y_train = None

        if self.weights is not None and self.k != self.weights.size:
            raise ValueError("The number of weights should be equal to k")
        if self.weights is not None and abs(self.weights.sum() - 1) > self.epsilon:
            warnings.warn("Weights should sum up to 1.")

    # Use abstractmethod decorator to ensure that all subclasses implement this method
    @abstractmethod
    def _predict_from_neighbors(self, neighbors):
        raise NotImplementedError()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("You must fit the model before predicting")

        if self.vectorize:
            # X shape: (M, D), self.X_train shape: (N, D)
            # By reshaping X to (M, 1, D), NumPy broadcasting creates a
            # giant difference matrix of shape (M, N, D).
            # We then square, sum along the feature axis (axis=2), and sqrt.
            diff = X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]
            distances = np.sqrt(np.sum(diff**2, axis=2))
            # `distances` is now a matrix of shape (M, N) where distances[i, j]
            # is the distance between test sample i and train sample j.

            # Get the indices of the k-nearest neighbors for each test sample
            # This gives a matrix of indices of shape (M, k)
            k_nearest_indices = np.argsort(distances, axis=1)[:, : self.k]

            # Get the labels of these neighbors
            # This uses advanced integer indexing to get a (M, k) matrix of labels
            k_nearest_labels = self.y_train[k_nearest_indices]

            # Apply the voting/averaging function row by row
            # np.apply_along_axis is a convenient way to do this
            predictions = np.apply_along_axis(
                self._predict_from_neighbors, axis=1, arr=k_nearest_labels
            )

            return predictions
        else:
            y_pred = np.empty(X.shape[0])
            # Iterate through each testing sample
            for i in range(X.shape[0]):
                test_sample = X[i]
                # Calculate the distance between the test sample and every train sample
                distances = np.array(
                    euclidean_distance(test_sample, train_sample)
                    for train_sample in self.X_train
                )
                # Get indices of the first k neighbors
                k_nearest_neighbors_indices = distances.argsort()[: self.k]
                # Get the labels
                k_nearest_neighbors = self.y_train[k_nearest_neighbors_indices]
                prediction = self._predict_from_neighbors(k_nearest_neighbors)
                y_pred[i] = prediction
            return y_pred


class KNearestNeighborsClassifier(KNearestNeighborsBase):
    """
    A k-nearest neighbors classifier using voting with weights as classification strategy.
    The labels should be non-negative integers.
    """

    def _predict_from_neighbors(self, neighbors):
        if self.weights is not None:
            counts = np.bincount(neighbors, weights=self.weights)
        else:
            counts = np.bincount(neighbors)
        return np.argmax(counts)


class KNearestNeighborsRegressor(KNearestNeighborsBase):
    """
    A k-nearest neighbors regressor using weighed average as regression strategy.
    """

    def _predict_from_neighbors(self, neighbors):
        if self.weights is not None:
            prediction = np.average(neighbors, weights=self.weights)
        else:
            prediction = np.average(neighbors)
        return prediction

