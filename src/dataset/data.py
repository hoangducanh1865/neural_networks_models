import tensorflow as tf
from src.config.config import Config as cfg


class Data:
    def __init__(self):
        self.features = None
        
        self.time = [0] * cfg.T
        for i in range(cfg.T):
            self.time[i] = i + 1
        self.time = tf.constant(self.time, dtype=tf.float32)
            
        self.x = tf.sin(0.01 * self.time) + tf.random.normal([cfg.T]) * 0.2
    
    def get_dataloader(self, train):
        features = [0] * cfg.TAU
        for i in range(cfg.TAU):
            features[i] = self.x[i : i + cfg.T - cfg.TAU]
        self.features = tf.stack(features, axis=1) # QUESTION: stack?
        
        self.labels = tf.reshape(self.x[cfg.TAU :], (-1, 1))
        
        if train:
            X, y = self.features[:cfg.NUM_TRAIN], self.labels[:cfg.NUM_TRAIN]
        else:
            X, y = self.features[cfg.NUM_TRAIN:], self.labels[cfg.NUM_TRAIN:]

        dataset = tf.data.Dataset.from_tensor_slices((X, y)) # QUESTION: from_tensor_slices?
        if train:
            dataset = dataset.shuffle(buffer_size=len(dataset)) # buffer_size=len(dataset) -> shuffle all
                                                                # OR: buffer_size=1000
        
        dataloader = dataset.batch(cfg.BATCH_SIZE)
        return dataloader
        