from typing import Type

import numpy as np

from deep_learning.activation_functions import ActivationFunction, Sigmoid
from deep_learning.loss_functions import Loss, SquareLoss

class Perceptron:
    """
    A layer of perceptrons.
    """
    def __init__(self, n_iterations: int=1000,
                 activation_function:Type[ActivationFunction]=Sigmoid,
                 loss_function:Type[Loss]=SquareLoss,
                 learning_rate: float=1e-3,
                 bias:bool=True):
        """
        Initialize a layer of perceptron.
        :param n_iterations: The number of iterations.
        :param activation_function: The activation function
        :param loss_function: The loss function
        :param learning_rate: The learning rate (step size to update the gradient).)
        :param bias: If true, a bias term is added.
        """
        self.n_iterations = n_iterations
        self.activation_function = activation_function()
        self.loss = loss_function()
        self.learning_rate = learning_rate
        self.bias = bias

        self.W = None

    def _initialize_parameter(self, n_features:int, n_outputs:int):
        """
        Randomly initialize the weights and biases of the perceptrons.
        """
        limit = 1 / np.sqrt(n_features)
        self.W = np.random.uniform(-limit, limit, (n_features, n_outputs))

    def fit(self, X:np.ndarray, y:np.ndarray):
        """
        Train the perceptrons.
        Each row of X is a sample, each column is a feature.
        Each row of y is the labels for the input, each column is the expected output of each perceptron
        :param X: (n_samples, n_features)
        :param y: (n_samples, n_perceptrons)
        """
        # If bias is used, we first concatenate a all one array with X
        if self.bias:
            X = np.concatenate((np.ones((X.shape[0], 1)), X), axis=1)

        n_samples, n_features = X.shape
        _, n_outputs = y.shape

        # Initialize the parameters
        self._initialize_parameter(n_features, n_outputs)

        for i in range(self.n_iterations):
            # Calculate output
            output = np.dot(X, self.W)
            y_pred = self.activation_function.value(output)

            # Calculate the loss gradient w.r.t the input of the activity function
            error_gradient = self.loss.gradient(y, y_pred) * self.activation_function.gradient(output)

            # Calculate the gradient of the loss w.r.t parameters
            grad_wrt_w = np.dot(X.T, error_gradient)

            # Update parameters
            self.W -= self.learning_rate * grad_wrt_w

    def predict(self, X:np.ndarray) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("Must fit before predicting")

        # Add the all one array to X if bias is needed.
        if self.bias:
            X = np.concatenate((np.ones((X.shape[0], 1)), X), axis=1)

        output = np.dot(X, self.W)
        y_pred = self.activation_function.value(output)
        return y_pred


