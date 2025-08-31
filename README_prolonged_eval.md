# Prolonged Evaluation Feature

This project now supports prolonged evaluation, where the model makes predictions over multiple timesteps instead of just the final timestep.

## How It Works

### Standard Evaluation (Default)
- Uses only the last hidden state of the LSTM
- Single prediction per input sequence
- Standard cross-entropy loss

### Prolonged Evaluation
- Uses the last N timesteps (configurable via `eval_steps`)
- Multiple predictions per input sequence (one per timestep)
- Loss is the mean of cross-entropy losses across all timesteps
- All predictions are compared to the same target label

## Configuration Options

### Model Configuration
```python
"model": {
    "use_prolonged_eval": True,  # Enable/disable prolonged evaluation
    "eval_steps": 500,          # Number of timesteps to use for evaluation
    # ... other model parameters
}
```

## Available Configurations

### Standard Configurations
- `configs/mnist_10class.py` - 10-class MNIST (standard evaluation)
- `configs/mnist_binary_4_9.py` - Binary classification 4 vs 9 (standard evaluation)

### Prolonged Evaluation Configurations
- `configs/mnist_10class_prolonged.py` - 10-class MNIST with prolonged evaluation
- `configs/mnist_binary_4_9_prolonged.py` - Binary classification 4 vs 9 with prolonged evaluation

## Usage Examples

```bash
# Standard binary classification
python main.py configs/mnist_binary_4_9.py

# Binary classification with prolonged evaluation
python main.py configs/mnist_binary_4_9_prolonged.py

# 10-class classification with prolonged evaluation
python main.py configs/mnist_10class_prolonged.py
```

## Technical Details

### Model Output Shapes
- **Standard**: `(batch_size, num_classes)`
- **Prolonged**: `(eval_steps, batch_size, num_classes)`

### Loss Calculation
- **Standard**: Single cross-entropy loss per batch
- **Prolonged**: Mean of cross-entropy losses across all timesteps

### Training Process
1. LSTM processes the entire sequence
2. For prolonged evaluation: takes the last `eval_steps` hidden states
3. Applies the same readout layer to all timesteps
4. Calculates loss for each timestep and averages them

## Benefits of Prolonged Evaluation

1. **Robustness**: Model learns to maintain consistent predictions over time
2. **Temporal Stability**: Encourages the model to converge to stable representations
3. **Better Generalization**: May improve performance on longer sequences
4. **Interpretability**: Can analyze how predictions evolve over time

## Customization

To create a custom prolonged evaluation configuration:

1. Copy an existing configuration file
2. Set `"use_prolonged_eval": True`
3. Adjust `"eval_steps"` to your desired number of timesteps
4. The `eval_steps` should be ≤ 784 (MNIST sequence length)

Example:
```python
"model": {
    "use_prolonged_eval": True,
    "eval_steps": 200,  # Use last 200 timesteps
    # ... other parameters
}
```
