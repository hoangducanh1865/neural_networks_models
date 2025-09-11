import tensorflow as tf
from src.config.config import Config as cfg 


class LinearRegression(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.num_features = cfg.TAU
        self.W = tf.Variable(tf.random.normal([self.num_features, 1]))
        self.b = tf.Variable(tf.zeros([1])) 
        
    def call(self, x):
        x = tf.matmul(x, self.W) + self.b
        return x
    
    def loss_fn(self, batch_size, y, y_hat):
        loss = 0.0
        for i in range(batch_size):
            loss = loss + (y[i] - y_hat[i]) ** 2
        loss = loss / tf.cast(batch_size, tf.float32)
        return loss
    
    def step(self, dL_dW, dL_db):
        self.W = self.W - cfg.LEARNING_RATE * dL_dW
        self.b = self.b - cfg.LEARNING_RATE * dL_db
        
    def calculate_gradients(self, batch_size, x, y, y_hat):
        dL_dW = -2 * tf.matmul(tf.transpose(x), (y - y_hat)) / tf.cast(batch_size, tf.float32)
            
        dL_db = 0.0
        for i in range(batch_size):
            dL_db = dL_db + (y[i] - y_hat[i])
        dL_db = -2 * dL_db / tf.cast(batch_size, tf.float32)
        
        return dL_dW, dL_db