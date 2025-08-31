#!/usr/bin/env python3
"""
Test script to check model output format and debug training issues.
This script will help identify what the model is actually returning vs what the training script expects.
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
import random

# Add the project root to the path
sys.path.append('.')

from models.LSTMWithLinearLayer import LSTMWithLinearLayer
from datasets.BinaryMNIST import BinaryMNISTDataset
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

def test_model_output_format():
    """Test the model output format to understand what's being returned."""
    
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
    
    print("=== Configuration ===")
    print(f"Model config: {config['model']}")
    print(f"Use prolonged eval: {config['model'].get('use_prolonged_eval', False)}")
    print(f"Eval steps: {config['model'].get('eval_steps', 500)}")
    print()
    
    # Setup device
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()
    
    # Create model
    model = LSTMWithLinearLayer(
        config['model']['input_size'], 
        config['model']['hidden_size'], 
        config['model']['output_size'],
        use_prolonged_eval=config['model'].get('use_prolonged_eval', False),
        eval_steps=config['model'].get('eval_steps', 500)
    ).to(device)
    
    print("=== Model Architecture ===")
    print(f"Model type: {type(model)}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Check if parameters require gradients
    print("=== Parameter Gradient Check ===")
    for name, param in model.named_parameters():
        print(f"  {name}: requires_grad = {param.requires_grad}")
    print()
    
    # Load a small batch of data
    MNIST_MEAN = 0.1307
    MNIST_STD = 0.3081
    mnist_transforms = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    full_train_dataset = torchvision.datasets.MNIST('.', train=True, download=True, transform=mnist_transforms)
    train_data = BinaryMNISTDataset(full_train_dataset, config['binary_digits'][0], config['binary_digits'][1])
    
    # Create a small data loader
    test_loader = DataLoader(train_data, batch_size=4, shuffle=True)
    
    print("=== Testing Model Output ===")
    
    # Get a batch
    X, y = next(iter(test_loader))
    print(f"Input shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Labels: {y}")
    print()
    
    # Move to device
    X = X.to(device)
    y = y.to(device)
    
    # Transpose input as done in training
    inputs = X.transpose(1, 0)  # Shape: (seq_len, batch_size, input_size)
    print(f"Transposed input shape: {inputs.shape}")
    print()
    
    # Test model forward pass in eval mode first
    model.eval()
    with torch.no_grad():
        output = model(inputs)
        
        print("=== Model Output Analysis (Eval Mode) ===")
        print(f"Output type: {type(output)}")
        
        if isinstance(output, tuple):
            print(f"Output is a tuple with {len(output)} elements")
            for i, elem in enumerate(output):
                print(f"  Element {i}: type={type(elem)}, shape={elem.shape if hasattr(elem, 'shape') else 'N/A'}")
                if hasattr(elem, 'shape'):
                    print(f"  Element {i} content (first few values): {elem.flatten()[:10]}")
        else:
            print(f"Output is a tensor with shape: {output.shape}")
            print(f"Output content (first few values): {output.flatten()[:10]}")
        
        print()
        
        # Test what the training script would do
        print("=== Training Script Logic Test ===")
        
        # Simulate the new training script logic
        if isinstance(output, tuple) and len(output) == 2:
            print("Training script would use: tuple branch")
            outputs, _ = output
            print(f"  Using 'outputs' with shape: {outputs.shape}")
            print(f"  This would be passed to criterion(outputs, labels)")
        else:
            print("Training script would use: else branch")
            if hasattr(output, 'shape') and len(output.shape) >= 2:
                print(f"  Using output[0] with shape: {output[0].shape}")
                print(f"  This would be passed to criterion(output[0], labels)")
            else:
                print(f"  Using output directly with shape: {output.shape}")
                print(f"  This would be passed to criterion(output, labels)")
        
        print()
        
        # Test loss computation
        print("=== Loss Computation Test ===")
        criterion = nn.CrossEntropyLoss()
        
        try:
            if isinstance(output, tuple) and len(output) == 2:
                outputs, _ = output
                loss = criterion(outputs, y)
                print(f"Loss (tuple branch): {loss.item():.6f}")
            else:
                if hasattr(output, 'shape') and len(output.shape) >= 2:
                    loss = criterion(output[0], y)
                    print(f"Loss (else branch, output[0]): {loss.item():.6f}")
                else:
                    loss = criterion(output, y)
                    print(f"Loss (else branch, output): {loss.item():.6f}")
        except Exception as e:
            print(f"Error computing loss: {e}")
        
        print()
        
        # Test accuracy computation
        print("=== Accuracy Computation Test ===")
        try:
            if isinstance(output, tuple) and len(output) == 2:
                outputs, _ = output
                if outputs.size(0) > 0:
                    last_output = outputs[-1]  # Shape: (batch_size, num_classes)
                    predictions = torch.argmax(last_output, dim=1)
                    accuracy = (predictions == y).float().mean().item()
                    print(f"Accuracy (tuple branch, last timestep): {accuracy:.6f}")
                    print(f"Predictions: {predictions}")
                    print(f"True labels: {y}")
            else:
                if hasattr(output, 'shape') and len(output.shape) >= 2:
                    predictions = torch.argmax(output[0], dim=1)
                    accuracy = (predictions == y).float().mean().item()
                    print(f"Accuracy (else branch, output[0]): {accuracy:.6f}")
                    print(f"Predictions: {predictions}")
                    print(f"True labels: {y}")
                else:
                    predictions = torch.argmax(output, dim=1)
                    accuracy = (predictions == y).float().mean().item()
                    print(f"Accuracy (else branch, output): {accuracy:.6f}")
                    print(f"Predictions: {predictions}")
                    print(f"True labels: {y}")
        except Exception as e:
            print(f"Error computing accuracy: {e}")
        
        print()
    
    # Test gradients in training mode
    print("=== Gradient Test (Training Mode) ===")
    model.train()  # Set to training mode
    model.zero_grad()  # Clear gradients
    
    # Forward pass in training mode (without torch.no_grad())
    output = model(inputs)
    
    print(f"Output in training mode: {type(output)}, shape: {output.shape if hasattr(output, 'shape') else 'N/A'}")
    
    try:
        if isinstance(output, tuple) and len(output) == 2:
            outputs, _ = output
            loss = criterion(outputs, y)
            print(f"Loss (tuple branch): {loss.item():.6f}")
        else:
            if hasattr(output, 'shape') and len(output.shape) >= 2:
                loss = criterion(output[0], y)
                print(f"Loss (else branch, output[0]): {loss.item():.6f}")
            else:
                loss = criterion(output, y)
                print(f"Loss (else branch, output): {loss.item():.6f}")
        
        # Check if loss requires grad
        print(f"Loss requires grad: {loss.requires_grad}")
        print(f"Loss grad_fn: {loss.grad_fn}")
        
        loss.backward()
        
        # Check gradients
        total_grad_norm = 0
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                total_grad_norm += grad_norm
                print(f"  {name}: grad_norm = {grad_norm:.6f}")
            else:
                print(f"  {name}: grad = None")
        
        print(f"Total gradient norm: {total_grad_norm:.6f}")
        
    except Exception as e:
        print(f"Error in gradient computation: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    print("=== Test Complete ===")

if __name__ == "__main__":
    test_model_output_format()
