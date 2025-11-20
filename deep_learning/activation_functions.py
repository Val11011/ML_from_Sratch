from abc import ABC, abstractmethod

import numpy as np

class ActivationFunction(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def value(self, x:np.ndarray) -> np.ndarray:
        raise NotImplementedError()

    @abstractmethod
    def gradient(self, x:np.ndarray) -> np.ndarray:
        raise NotImplementedError()

class Sigmoid(ActivationFunction):
    """
    Sigmoid function
    y = 1 / (1 + exp(-x))
    """
    def value(self, x:np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))


    def gradient(self, x: np.ndarray) -> np.ndarray:
        sigmoid_x = self.value(x)
        return sigmoid_x * (1 - sigmoid_x)

class ReLU(ActivationFunction):
    """
    ReLU function
    y = x if x >= 0
    y = 0 if x < 0
    """
    def value(self, x:np.ndarray) -> np.ndarray:
        return np.where(x >= 0, x, 0)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.where(x >= 0, 1, 0)