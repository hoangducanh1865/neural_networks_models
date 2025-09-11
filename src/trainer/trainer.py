import tensorflow as tf
from src.config.config import Config as cfg 


class Trainer:
    def __init__(self, model, dataloader):
        self.model = model
        self.dataloader = dataloader
    
    def fit(self, num_epochs=cfg.NUM_EPOCHS):
        for epoch in range(num_epochs):
            self.__train_epoch(epoch, self.dataloader)
    
    def __train_epoch(self, epoch, dataloader):
        for x_batch, y_batch in dataloader:
            self.__train_minibatch(x_batch, y_batch, epoch)
    
    def __train_minibatch(self, x, y, epoch):
        y_hat = self.model(x) # forwward
            
        batch_size = tf.shape(x)[0]
        
        loss = self.model.loss_fn(batch_size, y, y_hat)
        
        dL_dW, dL_db = self.model.calculate_gradients(batch_size, x, y, y_hat)
        
        self.model.step(dL_dW, dL_db)
        
        print(f"Epoch: {epoch + 1} - Loss: {loss.numpy().item():.4f}")