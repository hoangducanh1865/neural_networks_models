import torch
import torch.nn as nn
from src.config.config import Config as cfg 


class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_features = cfg.TAU
        self.W = nn.Parameter(torch.randn(self.num_features, 1))
        self.b = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        x = torch.matmul(x, self.W) + self.b
        return x
    
    def loss_fn(self, batch_size, y, y_hat):
        loss = 0.0
        for i in range(batch_size):
            loss = loss + (y[i] - y_hat[i]) ** 2
        loss = loss / batch_size
        return loss
    
    def step(self, dL_dW, dL_db):
        with torch.no_grad():
            self.W.data = self.W.data - cfg.LEARNING_RATE * dL_dW
            self.b.data = self.b.data - cfg.LEARNING_RATE * dL_db
        
    def calculate_gradients(self, batch_size, x, y, y_hat):
        dL_dW = -2 * torch.matmul(x.t(), (y - y_hat)) / batch_size
            
        dL_db = 0.0
        for i in range(batch_size):
            dL_db = dL_db + (y[i] - y_hat[i])
        dL_db = -2 * dL_db / batch_size
        
        return dL_dW, dL_db