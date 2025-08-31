import os
import json
import pprint
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import wandb
from utils.contexts import evaluating, training


def calculate_gradient_norms(net: nn.Module) -> dict:
    """
    Calculate the L2 norm of gradients for all parameters in the network.
    
    Args:
        net: The neural network module
        
    Returns:
        dict: Dictionary containing gradient norms for each parameter
    """
    gradient_norms = {}
    total_norm = 0.0
    max_norm = 0.0
    param_count = 0
    grad_count = 0
    
    for name, param in net.named_parameters():
        param_count += 1
        if param.grad is not None:
            grad_count += 1
            param_norm = param.grad.data.norm(2)
            gradient_norms[f"grad_norm/{name}"] = param_norm.item()
            total_norm += param_norm.item() ** 2
            max_norm = max(max_norm, param_norm.item())
    
    # Add total gradient norm
    gradient_norms["grad_norm/total"] = total_norm ** 0.5
    gradient_norms["grad_norm/max"] = max_norm
    gradient_norms["grad_norm/params_with_grad"] = grad_count
    gradient_norms["grad_norm/total_params"] = param_count
    
    return gradient_norms


def train(
    net: nn.Module,
    train_data_loader: DataLoader,
    test_data_loader: DataLoader,
    criterion: nn.Module,
    device: Optional[torch.device] = None
):
    config = wandb.config

    net = net.to(device)

    optimizer_config = {k: v for k, v in config['optimizer'].items() if k != 'name'}
    optimizer = getattr(optim, config['optimizer']['name'])(net.parameters(), **optimizer_config)

    wandb.watch(net,
                criterion=criterion,
                log="all",
                log_freq=5,
                log_graph=(True))

    model_save_dir_path = f"nets/{wandb.run.name}"
    os.makedirs(model_save_dir_path)

    with training(net):
        for epoch_idx in range(config['train']['n_epochs']):
            for batch_idx, (X, y) in enumerate(train_data_loader):
                optimizer.zero_grad()

                inputs = X.transpose(1, 0).to(device)
                labels = y.to(device)

                output = net(inputs)

                # Taking [0] as output is of shape  (1, batch_size, hidden_size)
                loss = criterion(output[0], labels)

                loss.backward()

                # Calculate and log gradient norms before clipping
                gradient_norms = calculate_gradient_norms(net)

                if 'grad_clip_value' in config['optimizer'].keys():
                    nn.utils.clip_grad_value_(
                        net.parameters(), clip_value=config['optimizer']['grad_clip_value'])

                optimizer.step()

                logging_data = {
                    "loss/train":
                    loss,
                    "average_sequence_loss/train":
                    loss,
                    "epoch":
                    epoch_idx,
                    "batch":
                    batch_idx,
                    "train_step":
                    config['task']['T'] * (batch_idx + 1) +
                    epoch_idx * len(train_data_loader) * config['task']['T'] - 1
                }
                
                # Add gradient norms to logging data
                logging_data.update(gradient_norms)

                pprint.pprint(logging_data)

                wandb.log(logging_data)

            with evaluating(net), torch.no_grad():
                number_correct = 0

                epoch_test_loss = 0.0

                for _, (X, y) in enumerate(test_data_loader):
                    inputs = X.transpose(1, 0).to(device)
                    labels = y.to(device)

                    output = net(inputs)

                    epoch_test_loss += criterion(output[0], labels)

                    number_correct += (torch.argmax(output[0], dim=1) == labels).sum().item()

                logging_data = {
                    "average_epoch_loss/test":
                    epoch_test_loss / len(test_data_loader),
                    "epoch":
                    epoch_idx,
                    "accuracy/test":
                    number_correct / (len(test_data_loader) * config['test']['batch_size'])
                }
                
                pprint.pprint(logging_data)

                wandb.log(logging_data)

                torch.save(net.state_dict(),
                           f"{model_save_dir_path}/epoch_{epoch_idx}.pth")