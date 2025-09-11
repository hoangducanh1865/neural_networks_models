import matplotlib.pyplot as plt
from src.dataset.data import Data
from src.models.rnn.rnn import RNN
from src.trainer.trainer import Trainer


def main():
    data = Data()
    dataloader = data.get_dataloader(train=True)
    
    model = RNN()
    
    trainer = Trainer(model, dataloader)
    trainer.fit()
    

if __name__ == "__main__":
    main()