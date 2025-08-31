import random
import sys
import os

import torch
import torch.nn as nn

import numpy as np

import wandb

from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms

from datasets.SequentialMNIST import SequentialMNIST
from datasets.BinaryMNIST import BinaryMNISTDataset
from utils.contexts import evaluating

# from utils.train import train
from utils.old_train import train
from models.LSTMWithLinearLayer import LSTMWithLinearLayer



device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

print(f'Device: {device}')

# Load configuration from command line argument or default to binary
if len(sys.argv) > 1:
    config_file = sys.argv[1]
else:
    config_file = "configs/mnist_binary_4_9.py"  # Default to binary classification

# Check for additional command line arguments
use_minimal_dataset = False
plot_outputs = False

for arg in sys.argv[2:]:
    if arg == '--minimal':
        use_minimal_dataset = True
    elif arg == '--plot':
        plot_outputs = True

# Import the configuration
sys.path.append(os.path.dirname(config_file))
config_module = __import__(os.path.basename(config_file).replace('.py', ''))
config = config_module.config

print(f"Using configuration: {config_file}")
if use_minimal_dataset:
    print("MINIMAL DATASET MODE: Training on only 2 samples")
if plot_outputs:
    print("Output plotting enabled - will create plots during evaluation")


SEED = 0

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)



MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

mnist_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])


# Load full MNIST datasets
full_train_dataset = torchvision.datasets.MNIST('.', train=True, download=True, transform=mnist_transforms)
full_test_dataset = torchvision.datasets.MNIST('.', train=False, download=True, transform=mnist_transforms)

# Create datasets based on configuration
if config.get('dataset_type') == 'binary_mnist':
    # Binary classification dataset
    train_data = BinaryMNISTDataset(full_train_dataset, config['binary_digits'][0], config['binary_digits'][1])
    test_data = BinaryMNISTDataset(full_test_dataset, config['binary_digits'][0], config['binary_digits'][1])
    
    print(f"Training on binary classification: {config['binary_digits'][0]} vs {config['binary_digits'][1]}")
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
else:
    # Full MNIST dataset (10-class classification)
    train_data = SequentialMNIST(full_train_dataset)
    test_data = SequentialMNIST(full_test_dataset)
    
    print("Training on full MNIST dataset (10-class classification)")
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")

# Limit dataset to 2 samples if minimal mode is enabled
if use_minimal_dataset:
    # Create a subset with only 2 samples
    from torch.utils.data import Subset
    train_data = Subset(train_data, indices=range(20))
    test_data = Subset(test_data, indices=range(20))
    print(f"MINIMAL MODE: Limited to 2 samples each")
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")

train_data_loader = DataLoader(train_data, batch_size=config['train']['batch_size'])
test_data_loader = DataLoader(test_data, batch_size=config['test']['batch_size'])


# Custom loss function for prolonged evaluation
class ProlongedCrossEntropyLoss(nn.Module):
    def __init__(self, use_prolonged_eval=False, eval_steps=500, original_seq_len=784):
        super().__init__()
        self.use_prolonged_eval = use_prolonged_eval
        self.eval_steps = eval_steps
        self.original_seq_len = original_seq_len
        self.cross_entropy = nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, outputs, targets):
        if self.use_prolonged_eval:
            # outputs shape: (original_seq_len + eval_steps, batch_size, num_classes)
            # targets shape: (batch_size,)
            
            # Extract only the evaluation period (the zero-padded timesteps)
            eval_start = self.original_seq_len
            eval_outputs = outputs[eval_start:]  # Shape: (eval_steps, batch_size, num_classes)
            
            # Calculate loss for each timestep in the evaluation period
            losses = []
            for t in range(eval_outputs.size(0)):
                loss_t = self.cross_entropy(eval_outputs[t], targets)
                losses.append(loss_t)
            
            # Stack losses and take mean across timesteps and batch
            losses = torch.stack(losses)  # Shape: (eval_steps, batch_size)
            return losses.mean()
        else:
            # Standard single timestep loss
            return self.cross_entropy(outputs, targets).mean()


# Get prolonged evaluation settings from config
use_prolonged_eval = config.get('model', {}).get('use_prolonged_eval', False)
eval_steps = config.get('model', {}).get('eval_steps', 500)
original_seq_len = config.get('task', {}).get('T', 784)  # MNIST sequence length

if use_prolonged_eval:
    print(f"Using prolonged evaluation with {eval_steps} timesteps")
    print(f"Original sequence length: {original_seq_len}")
    print(f"Extended sequence length: {original_seq_len + eval_steps}")
    criterion = ProlongedCrossEntropyLoss(use_prolonged_eval=True, eval_steps=eval_steps, original_seq_len=original_seq_len)
else:
    print("Using standard single timestep evaluation")
    criterion = nn.CrossEntropyLoss()

# Single function to make sure the same network can be used for single instance training, sweeps and test run visualization
def create_net():
    return LSTMWithLinearLayer(
        config['model']['input_size'], 
        config['model']['hidden_size'], 
        config['model']['output_size'],
        use_prolonged_eval=use_prolonged_eval,
        eval_steps=eval_steps
    )


# Plotting option - can be enabled via command line argument or config
if not plot_outputs:  # Only set from config if not already set by command line
    plot_outputs = config.get('plot_outputs', False)


PROJECT = "LSTM-Sequential-MNIST"
ENTITY = "kabir-dabholkar"

with wandb.init(project=PROJECT, entity=ENTITY, config=config):
    # train(create_net(), train_data_loader, test_data_loader, criterion, device, plot_outputs=plot_outputs)
    train(create_net(), train_data_loader, test_data_loader, criterion, device) #, plot_outputs=plot_outputs)