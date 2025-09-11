import torch
import torch.utils.data as data
from src.config.config import Config as cfg


class Dataset:
    def __init__(self):
        self.features = None
        
        self.time = [0] * cfg.T
        for i in range(cfg.T):
            self.time[i] = i + 1
        self.time = torch.tensor(self.time, dtype=torch.float32)
            
        self.x = torch.sin(0.01 * self.time) + torch.randn(cfg.T) * 0.2
    
    def get_dataloader(self, train):
        features = [None] * cfg.TAU
        for i in range(cfg.TAU):
            features[i] = self.x[i : i + cfg.T - cfg.TAU]
        self.features = torch.stack(features, dim=1) # Stack along feature dimension
        
        self.labels = self.x[cfg.TAU :].reshape(-1, 1)
        
        if train:
            X, y = self.features[:cfg.NUM_TRAIN], self.labels[:cfg.NUM_TRAIN]
        else:
            X, y = self.features[cfg.NUM_TRAIN:], self.labels[cfg.NUM_TRAIN:]

        dataset = data.TensorDataset(X, y)
        dataloader = data.DataLoader(
            dataset, 
            batch_size=cfg.BATCH_SIZE, 
            shuffle=train
        )
        return dataloader
        