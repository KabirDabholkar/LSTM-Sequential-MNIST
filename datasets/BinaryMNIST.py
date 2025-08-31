import torch
from torch.utils.data import Dataset


class BinaryMNISTDataset(Dataset):
    """Dataset that filters MNIST to only include specified digits and remaps labels to 0 and 1"""
    
    def __init__(self, mnist_dataset, digit1, digit2):
        self.mnist_dataset = mnist_dataset
        self.digit1, self.digit2 = digit1, digit2
        
        # Filter indices for the two digits
        self.indices = []
        for i, (_, label) in enumerate(mnist_dataset):
            if label in [digit1, digit2]:
                self.indices.append(i)
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        image, target = self.mnist_dataset[self.indices[idx]]
        
        # Remap labels: digit1 -> 0, digit2 -> 1
        if target == self.digit1:
            target = 0
        else:  # target == self.digit2
            target = 1
            
        # Return flattened image in shape (time steps = 784, dimensionality = 1)
        return image.view(-1, 1), target
