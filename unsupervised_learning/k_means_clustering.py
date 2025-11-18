from typing import Tuple
import numpy as np
from sklearn.metrics import euclidean_distances

from utils.data_operation import DistanceMetrics

class KMeansClustering:
    """
    A K means clustering algorithm that groups data points into k clusters,
    with no label needed.
    """
    def __init__(self, max_iters: int = 100, k: int = 10):
        self.max_iters = max_iters
        self.num_clusters = k

        self.centroids = None
        self.X_train = None
        self.labels = None


    def _initialize_centroids(self, X: np.ndarray):
        """
        Initialize the centroids by randomly selecting a subset of data points.
        """
        chosen_indices = np.random.choice(X.shape[0], self.num_clusters, replace=False)
        self.centroids = X[chosen_indices]

    def _assign_cluster_labels(self, X: np.ndarray):
        """
        Assign the labels to each data point.
        """
        self.labels = np.zeros(X.shape[0])
        for sample_index in range(X.shape[0]):
            sample = X[sample_index]
            distances = DistanceMetrics.euclidean_distance(sample, self.centroids)
            label = distances.argmin()
            self.labels[sample_index] = label

    def _update_centroids(self, X: np.ndarray):
        """
        Update each centroid as mean of all points in its group
        """
        centroids = np.empty((self.num_clusters, X.shape[1]))
        for centroid_index in range(self.num_clusters):
            centroids[centroid_index] = X[self.labels == centroid_index].mean(axis=0)
        self.centroids = centroids


    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the data and find the cluster centroids.
        All cluster centroids will be initialized from input data samples
        :return: a tuple containing the centroids and cluster labels for each data sample
        """
        num_samples, num_features = X.shape

        self._initialize_centroids(X)

        for _ in range(self.max_iters):
            # Make a copy of the old centroids to check if the iteration has already converged.
            old_centroids = self.centroids.copy()

            # Assign labels to input data based on current cluster centroids
            self._assign_cluster_labels(X)
            # Update cluster centroids as mean of all data points from its group
            self._update_centroids(X)

            # If there is no change in current iteration, we early stop.
            is_converged = np.allclose(old_centroids, self.centroids)
            if is_converged:
                break

        return self.centroids, self.labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the labels for each data point.
        """
        if self.centroids is None:
            raise RuntimeError("KMeansClustering.fit must be called before predicting.")

        self._assign_cluster_labels(X)
        return self.labels