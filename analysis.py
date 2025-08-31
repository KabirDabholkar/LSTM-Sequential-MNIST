import random

import torch
import torch.nn as nn

import numpy as np

from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from datasets.SequentialMNIST import SequentialMNIST
from utils.contexts import evaluating

from utils.train import train
from models.LSTMWithLinearLayer import LSTMWithLinearLayer

import matplotlib.pyplot as plt

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

print(f'Device: {device}')


config = {
    "criterion": {"name": "CrossEntropyLoss"},
    "model": {
        "input_size": 1,
        "hidden_size": 128,
        "output_size": 10,
        "name": "linear_LSTM",
    },
    "optimizer": {
        "grad_clip_value": 1.0,
        "lr": 0.001,
        "momentum": 0.0,
        "name": "RMSprop",
        "weight_decay": 0.0,
    },
    "task": {"T": 784, "name": "sequential_mnist"},
    "test": {"batch_size": 1024},
    "train": {"batch_size": 100, "n_epochs": 100},
}


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

mnist_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])
train_data = SequentialMNIST(torchvision.datasets.MNIST('.', train=True, download=True, transform=mnist_transforms))

train_data_loader = DataLoader(train_data, batch_size=config['train']['batch_size'])

test_data = SequentialMNIST(torchvision.datasets.MNIST('.', train=False, download=True, transform=mnist_transforms))

test_data_loader = DataLoader(test_data, batch_size=config['test']['batch_size'])


net_path = 'nets/gallant-plasma-5/epoch_90.pth'
# net = LSTMWithLinearLayer(1, 128, 10)
create_net = lambda: LSTMWithLinearLayer(config['model']['input_size'], config['model']['hidden_size'], config['model']['output_size'])
net = create_net()
net.load_state_dict(torch.load(net_path))
net = net.to(device)
net.eval()


# Compute test accuracy
correct = 0
total = 0

# Use smaller batch size to avoid OOM
test_batch_size = 32
test_loader = DataLoader(test_data, batch_size=test_batch_size)

with torch.no_grad():
    for data, target in test_loader:
        data = data.to(device)
        target = target.to(device)
        
        # Transpose input to match training format: [seq_len, batch_size, input_size]
        data = data.transpose(1, 0)
        
        output = net(data)  # Shape: [num_layers, batch_size, hidden_size]
        # Take prediction from the first (and only) layer
        output = output[0]  # Shape: [batch_size, hidden_size]
        pred = output.argmax(dim=1)  # Shape: [batch_size]
        correct += pred.eq(target).sum().item()
        total += target.size(0)
        
        # Clear GPU cache after each batch
        torch.cuda.empty_cache()

test_accuracy = 100. * correct / total
print(f'Test Accuracy: {test_accuracy:.2f}%')
