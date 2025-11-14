import numpy as np

class Sigmoid:
    """
    Sigmoid(x) to get the value of sigmoid function
    Sigmoid.gradient(x) to get the gradient of sigmoid function
    """
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        sigmoid_x = self.__call__(x)
        return sigmoid_x * (1 - sigmoid_x)