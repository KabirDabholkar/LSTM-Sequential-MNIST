#!/usr/bin/env python3
"""
Quick training test to see if the model actually learns over a few steps.
"""

import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

# Add the project root to the path
sys.path.append('.')

from models.LSTMWithLinearLayer import LSTMWithLinearLayer
from datasets.BinaryMNIST import BinaryMNISTDataset
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

def quick_training_test():
    """Run a few training steps to see if loss decreases."""
    
    # Set random seeds for reproducibility
    SEED = 0
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    
    # Load configuration
    config_file = "configs/mnist_binary_0_1.py"
    sys.path.append(os.path.dirname(config_file))
    config_module = __import__(os.path.basename(config_file).replace('.py', ''))
    config = config_module.config
    
    print("=== Quick Training Test ===")
    print(f"Config: {config}")
    print()
    
    # Setup device
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Create model
    model = LSTMWithLinearLayer(
        config['model']['input_size'], 
        config['model']['hidden_size'], 
        config['model']['output_size'],
        use_prolonged_eval=config['model'].get('use_prolonged_eval', False),
        eval_steps=config['model'].get('eval_steps', 500)
    ).to(device)
    
    # Create optimizer
    optimizer = getattr(optim, config['optimizer']['name'])(
        model.parameters(),
        lr=config['optimizer']['lr'],
        momentum=config['optimizer']['momentum'],
        weight_decay=config['optimizer']['weight_decay']
    )
    
    # Create criterion
    criterion = nn.CrossEntropyLoss()
    
    # Load data
    MNIST_MEAN = 0.1307
    MNIST_STD = 0.3081
    mnist_transforms = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    full_train_dataset = torchvision.datasets.MNIST('.', train=True, download=True, transform=mnist_transforms)
    train_data = BinaryMNISTDataset(full_train_dataset, config['binary_digits'][0], config['binary_digits'][1])
    train_loader = DataLoader(train_data, batch_size=config['train']['batch_size'], shuffle=True)
    
    print(f"Training samples: {len(train_data)}")
    print(f"Batch size: {config['train']['batch_size']}")
    print(f"Steps per epoch: {len(train_loader)}")
    print()
    
    # Run a few training steps
    model.train()
    losses = []
    
    print("=== Training Steps ===")
    for step, (X, y) in enumerate(train_loader):
        if step >= 10:  # Only run 10 steps
            break
            
        optimizer.zero_grad()
        
        # Move to device
        X = X.to(device)
        y = y.to(device)
        
        # Forward pass
        inputs = X.transpose(1, 0)
        output = model(inputs)
        
        # Compute loss
        loss = criterion(output[0], y)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        nn.utils.clip_grad_value_(
            model.parameters(), clip_value=config['optimizer']['grad_clip_value']
        )
        
        # Optimizer step
        optimizer.step()
        
        losses.append(loss.item())
        
        print(f"Step {step}: Loss = {loss.item():.6f}")
        
        # Check gradients
        total_grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        print(f"  Grad norm: {total_grad_norm:.6f}")
        
        # Check parameter updates
        if step > 0:
            param_change = 0
            for name, param in model.named_parameters():
                if hasattr(param, 'data_prev'):
                    change = (param.data - param.data_prev).norm().item()
                    param_change += change
                param.data_prev = param.data.clone()
            print(f"  Param change: {param_change:.6f}")
        
        print()
    
    print("=== Loss Summary ===")
    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Final loss: {losses[-1]:.6f}")
    print(f"Loss change: {losses[-1] - losses[0]:.6f}")
    print(f"Loss decreasing: {losses[-1] < losses[0]}")
    
    # Check if loss is actually decreasing
    if len(losses) > 1:
        decreasing_steps = sum(1 for i in range(1, len(losses)) if losses[i] < losses[i-1])
        print(f"Steps with decreasing loss: {decreasing_steps}/{len(losses)-1}")
    
    print()
    print("=== Test Complete ===")

if __name__ == "__main__":
    quick_training_test()
