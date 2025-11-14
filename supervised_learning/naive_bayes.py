from typing import List

import numpy as np


class NaiveBayesClassifier:
    """
    A Naive Bayes classifier, can deal with both continuous and categorical features.
    It does classification by calculating the log posterior probabilities.
    For every categorical feature, the probability of some value given some label is recorded.
    For every continuous feature, the gaussian mean and standard deviation given some label is recorded.
    Categorical features should be 0, 1, ... or 0.0, 1.0, ...
    Class labels can be integers, floating points, strings or objects.
    """

    def __init__(
        self, categorical: List[int] | None = None, continuous: List[int] | None = None
    ):
        """
        Initialize the model by specifying which features are categorical or continuous.
        Only one of both and at least one should be specified.
        The two arguments should be specified as a list of integers.
        E.g categorical=[0, 2, 3] indicates that column 0, 2, 3 are categorical features.
        And the rest will are continuous features.
        :param categorical:
        :param continuous:
        """
        self.categorical = categorical
        self.categorical_specified = False
        if self.categorical is not None:
            self.categorical_specified = True

        self.continuous = continuous
        self.continuous_specified = False
        if self.continuous is not None:
            self.continuous_specified = True

        self.X_train = None
        self.y_train = None

        # One and only one of 'categorical' and 'continuous' should be specified
        if not self.categorical_specified and not self.continuous_specified:
            raise ValueError("Must specify either continuous or categorical")
        if self.categorical_specified and self.continuous_specified:
            raise ValueError("Must specify only one of continuous or categorical")

    def _calculate_log_continuous_likelihood(self, mean, std, x):
        eps = 1e-15 # Avoid zero division error
        coefficient = 1.0 / (np.sqrt(2.0 * np.pi) * std + eps)
        exponent = np.exp(-0.5 * ((x-mean)/ (std + eps))**2)
        return np.log(coefficient * exponent)

    def _calculate_log_categories_likelihood(self, likelihood_array, x):
        return np.log(likelihood_array[x.astype(int)])

    def _calculate_log_prior_probability(self, c):
        """Calculate the prior probability of some class"""
        return np.log(np.mean(self.y_train == c))

    def fit(self, X:np.ndarray, y:np.ndarray):
        self.X_train = X
        self.y_train = y
        n_samples, n_features = X.shape
        self.n_features_ = n_features

        # Make sure the number of features is big enough
        if self.categorical_specified and np.max(self.categorical) > n_features - 1:
            raise ValueError("The specified categorical features exceeds the number of features available")
        if self.continuous_specified and np.max(self.continuous) > n_features - 1:
            raise ValueError("The specified continuous features exceeds the number of features available")

        # Get sets for two types of indices
        all_features_indices = set(range(n_features))
        if self.categorical_specified:
            categorical_features_indices = set(self.categorical)
            continuous_features_indices = all_features_indices - categorical_features_indices
        else:
            continuous_features_indices = set(self.continuous)
            categorical_features_indices = all_features_indices - continuous_features_indices

        self.classes_ = np.unique(y)
        self.num_classes = len(self.classes_)
        self.prior_probabilities_ = {}

        # Calculate prior probabilities
        for c in self.classes_:
            self.prior_probabilities_[c] = self._calculate_log_prior_probability(c)

        # Use a list to store information for each feature
        self.feature_info_ = []

        # Iterate through all features
        for feature_index in range(n_features):
            feature_params_by_class = {'type': 'continuous',}
            is_continuous = True if feature_index in continuous_features_indices else False
            if not is_continuous:
                num_categories = int(np.max(X[:, feature_index]) + 1)
                feature_params_by_class = {'type': 'categorical',}

            # Iterate through all classes
            for c in self.classes_:
                X_where_c = X[y == c, feature_index]
                if is_continuous:
                    # Calculate mean and standard deviation
                    mean = np.mean(X_where_c)
                    std = np.std(X_where_c)
                    feature_params_by_class[c] = (mean, std)
                else:
                    # Calculate frequency of each possible feature value
                    # Specify minlength=num_categories in case some value might not appear
                    # in current group( grouped by class) but appear in the feature
                    counts = np.bincount(X_where_c.astype(int), minlength=num_categories)
                    smoothed_counts = counts + 1
                    probabilities = smoothed_counts / np.sum(smoothed_counts)
                    feature_params_by_class[c] = probabilities

            self.feature_info_.append(feature_params_by_class)

    def _classify(self, sample):
        # Initialize probabilities with log prior probabilities
        probabilities = {**self.prior_probabilities_}
        # Iterate through every feature and calculate the likelihood
        for feature_index in range(self.n_features_):
            feature_type = self.feature_info_[feature_index]['type']
            feature_value = sample[feature_index]
            # Calculate likelihood for each class
            for c in self.classes_:
                if feature_type == 'continuous':
                    mean, std = self.feature_info_[feature_index][c]
                    probabilities[c] += self._calculate_log_continuous_likelihood(mean, std, feature_value)
                else:
                    likelihood_array = self.feature_info_[feature_index][c]
                    probabilities[c] += self._calculate_log_categories_likelihood(likelihood_array, feature_value)

        # Get the prediction
        prediction = max(probabilities, key=probabilities.get)
        return prediction

    def predict(self, X:np.ndarray) -> np.ndarray:
        predictions = np.empty(X.shape[0])
        # Iterate through and do prediction for every test sample
        for sample_index in range(X.shape[0]):
            sample = X[sample_index, :]
            pred = self._classify(sample)
            predictions[sample_index] = pred
        return predictions
