import tensorflow as tf
from src.models.linear_regression.linear_regression import LinearRegression
from src.config.config import Config as cfg


class RNN(LinearRegression):
    def __init__(self):
        super().__init__()        
    