from typing import Literal, Tuple

import numpy as np

from utils.data_operation import DistanceMetrics

class KMedoidsClustering:
    """
    A clustering algorithm that first assign samples to randomly selected medoids,
    and then try to swap medoids with non-medoids. If the cost is lower after swap,
    we keep the swap and update medoids. Otherwise, we undo the swap.
    If no effective swap is found after trying all possible swaps,
    the algorithm is deemed converged.
    """

    def __init__(
        self,
        k: int = 2,
        max_iter: int = 100,
        distance_metric: str = Literal["euclidean", "manhattan", "cosine"],
    ) -> None:
        self.num_clusters = k
        self.max_iter = max_iter

        available_metrics = {
            'euclidean': DistanceMetrics.euclidean_distance,
            'manhattan': DistanceMetrics.manhattan_distance,
            'cosine': DistanceMetrics.cosine_distance,
        }
        # Get the static method used to calculate distance
        self.distance_metric = available_metrics.get(distance_metric)
        if self.distance_metric is None:
            raise ValueError(f"Unknown distance metric: {distance_metric}. "
                             f"Available metrics are {list(available_metrics.keys())}")

        self.medoids = None

    def _initialize_medoids_index(self, X: np.ndarray) -> np.ndarray:
        """
        Randomly initialize the medoids from input data samples.
        Return the medoid indices
        """
        n_samples = X.shape[0]
        return  np.random.choice(n_samples, self.num_clusters, replace=False)

    def _assign_cluster_labels(self, X: np.ndarray,
                               medoid_indices: np.ndarray | None = None,
                               medoids:np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign cluster labels to each data point.
        Return the cluster labels and the cost value for each data point.
        If 'medoid_indices' is provided, the medoids are samples in X index with medoid_indices
        If 'medoids' is provided, it is used as medoids
        Basically, when fitting, we use medoid_indices, and when predicting, we use medoids
        """
        medoids = X[medoid_indices] if medoid_indices else medoids
        labels = np.empty(X.shape[0])
        costs = np.empty(X.shape[0])

        # Iterate through every data sample, assign it with a cluster label and store the cost
        for sample_idx in range(X.shape[0]):
            sample = X[sample_idx]
            distances = self.distance_metric(sample, medoids)
            cluster_idx = np.argmin(distances)
            costs[sample_idx] = distances[cluster_idx]
            labels[sample_idx] = cluster_idx

        return labels, costs

    def _get_non_medoid_indices(self, medoid_indices, n_samples) -> np.ndarray:
        full_set = set(range(n_samples))
        medoid_set = set(medoid_indices)
        non_medoid_set = full_set - medoid_set
        return np.array(list(non_medoid_set))

    def fit(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the data and find the cluster medoids.
        :return: a tuple containing the medoids and cluster labels for each data sample
        """
        # 1. Initialization
        medoid_indices = self._initialize_medoids_index(X)
        labels, costs = self._assign_cluster_labels(X, medoid_indices)
        cost = np.sum(costs)

        # 2. Iterate to convergence or maximum number of iterations
        for iteration in range(self.max_iter):
            # 2.1 Store the best result so far for current iteration
            best_medoid_indices = medoid_indices
            best_cost = cost
            best_labels = labels

            # Get the indices of all of non-medoid samples
            non_medoid_indices = self._get_non_medoid_indices(medoid_indices, X.shape[0])

            # 2.2 Iterate every medoid
            for medoid_index in medoid_indices:


                # 2.3 For every medoid, we iterate through every non medoids and try swapping
                for non_medoid_index in non_medoid_indices:
                    new_medoid_indices = medoid_indices.copy()
                    new_medoid_indices[new_medoid_indices==medoid_index] = non_medoid_index

                    # 2.4 Calculate new labels and costs for the new medoids
                    new_labels, new_costs = self._assign_cluster_labels(X, new_medoid_indices)
                    new_cost = np.sum(new_costs)

                    # 2.5 If the swap is a success, we update the current best
                    if new_cost < best_cost:
                        best_cost = new_cost
                        best_labels = new_labels
                        best_medoid_indices = new_medoid_indices

            # 2.6 After trying all possible swaps, we keep the best one if there is any improvement.
            # Otherwise, the algorithm has converged, so we stop.
            if best_cost < cost:
                cost = best_cost
                labels = best_labels
                medoid_indices = best_medoid_indices
            else:
                break

        self.medoids = X[medoid_indices]
        return self.medoids, labels

    def predict(self, X:np.ndarray) -> np.ndarray:
        """
        Predict cluster label for each data sample.
        Can only be called after fit.
        """
        if self.medoids is None:
            raise RuntimeError("Must call fit before predict.")

        labels, _ = self._assign_cluster_labels(X, medoids=self.medoids)
        return labels