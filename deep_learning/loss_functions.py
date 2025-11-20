from abc import ABC, abstractmethod

import numpy as np

class Loss(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def loss(self, y, y_pred):
        raise NotImplementedError()

    @abstractmethod
    def gradient(self, y, y_pred):
        raise NotImplementedError


class SquareLoss(Loss):
    def loss(self, y, y_pred):
        return 0.5 * np.square(y - y_pred)

    def gradient(self, y, y_pred):
        return - (y - y_pred)