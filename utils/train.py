import os
import pprint
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

import wandb
from utils.contexts import evaluating, training


def plot_outputs_over_time(outputs, labels, epoch_idx, num_examples_per_digit=5, original_seq_len=784):
    """
    Plot outputs over time for examples of each digit.
    
    Args:
        outputs: tensor of shape (seq_len, batch_size, num_classes)
        labels: tensor of shape (batch_size,)
        epoch_idx: current epoch for the plot title
        num_examples_per_digit: number of examples to plot for each digit
        original_seq_len: length of the original sequence (before zero padding)
    """
    seq_len, batch_size, num_classes = outputs.shape
    
    # Convert to numpy for plotting
    outputs_np = outputs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    
    # Get unique digits in the batch
    unique_digits = np.unique(labels_np)
    
    # Create figure
    fig, axes = plt.subplots(len(unique_digits), 1, figsize=(15, 3 * len(unique_digits)))
    if len(unique_digits) == 1:
        axes = [axes]
    
    # Colors for different digits
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_digits)))
    
    for i, digit in enumerate(unique_digits):
        ax = axes[i]
        
        # Find examples of this digit
        digit_indices = np.where(labels_np == digit)[0]
        
        # Take up to num_examples_per_digit examples
        num_examples = min(num_examples_per_digit, len(digit_indices))
        selected_indices = digit_indices[:num_examples]
        
        # Plot outputs over time for each example
        for j, idx in enumerate(selected_indices):
            # Get the output probabilities for this example
            example_outputs = outputs_np[:, idx, :]  # Shape: (seq_len, num_classes)
            
            # Plot each class output over time
            for class_idx in range(num_classes):
                ax.plot(example_outputs[:, class_idx], 
                       alpha=0.7, 
                       linewidth=1,
                       label=f'Class {class_idx}' if j == 0 else "")
        
        # Add vertical line to separate original sequence from evaluation period
        if seq_len > original_seq_len:
            ax.axvline(x=original_seq_len, color='red', linestyle='--', alpha=0.8, label='Evaluation Start')
            ax.axvspan(original_seq_len, seq_len, alpha=0.1, color='red', label='Zero Input Period')
        
        ax.set_title(f'Digit {digit} - Epoch {epoch_idx} (Seq: {seq_len} timesteps)')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Output Probability')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Log to wandb
    wandb.log({f"outputs_over_time_epoch_{epoch_idx}": wandb.Image(fig)})
    plt.close(fig)


def train(
    net: nn.Module,
    train_data_loader: DataLoader,
    test_data_loader: DataLoader,
    criterion: nn.Module,
    device: Optional[torch.device] = None,
    plot_outputs: bool = False
):
    config = wandb.config

    net = net.to(device)

    optimizer = getattr(optim, config['optimizer']['name'])(net.parameters(),
                          lr=config['optimizer']['lr'],
                          momentum=config['optimizer']['momentum'],
                          weight_decay=config['optimizer']['weight_decay'])

    wandb.watch(net,
                criterion=criterion,
                log="all",
                log_freq=5,
                log_graph=(True))

    model_save_dir_path = f"nets/{wandb.run.name}"
    os.makedirs(model_save_dir_path)

    # Get original sequence length for plotting
    original_seq_len = config.get('task', {}).get('T', 784)

    with training(net):
        for epoch_idx in range(config['train']['n_epochs']):
            for batch_idx, (X, y) in enumerate(train_data_loader):
                optimizer.zero_grad()

                inputs = X.transpose(1, 0).to(device)
                labels = y.to(device)

                model_output = net(inputs)

                # Handle different output formats from the model
                if isinstance(model_output, tuple) and len(model_output) == 2:
                    # Prolonged evaluation: model_output is (outputs, eval_steps)
                    outputs, _ = model_output
                    loss = criterion(outputs, labels)
                else:
                    # Standard evaluation: model_output is the output directly (original format)
                    # Taking [0] as output is of shape (1, batch_size, hidden_size)
                    loss = criterion(model_output[0], labels)

                loss.backward()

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

                pprint.pprint(logging_data)

                wandb.log(logging_data)

            with evaluating(net), torch.no_grad():
                number_correct = 0

                epoch_test_loss = 0.0
                plot_created = False

                for batch_idx, (X, y) in enumerate(test_data_loader):
                    inputs = X.transpose(1, 0).to(device)
                    labels = y.to(device)

                    model_output = net(inputs)

                    # Handle different output formats from the model
                    if isinstance(model_output, tuple) and len(model_output) == 2:
                        # Prolonged evaluation: model_output is (outputs, eval_steps)
                        outputs, _ = model_output
                        epoch_test_loss += criterion(outputs, labels)
                        
                        # For accuracy calculation, use the last timestep prediction
                        if outputs.size(0) > 0:
                            last_output = outputs[-1]  # Shape: (batch_size, num_classes)
                            number_correct += (torch.argmax(last_output, dim=1) == labels).sum().item()
                        
                        # Create plot for the first batch if plotting is enabled
                        if plot_outputs and not plot_created:
                            plot_outputs_over_time(outputs, labels, epoch_idx, original_seq_len=original_seq_len)
                            plot_created = True
                    else:
                        # Standard evaluation: model_output is the output directly (original format)
                        # Taking [0] as output is of shape (1, batch_size, hidden_size)
                        epoch_test_loss += criterion(model_output[0], labels)
                        number_correct += (torch.argmax(model_output[0], dim=1) == labels).sum().item()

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
