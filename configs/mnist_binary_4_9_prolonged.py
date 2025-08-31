# Configuration for binary MNIST classification (digits 4 vs 9) with prolonged evaluation
config = {
    "criterion": {"name": "CrossEntropyLoss"},
    "model": {
        "input_size": 1,
        "hidden_size": 128,
        "output_size": 2,  # 2 classes for binary classification
        "name": "linear_LSTM",
        "use_prolonged_eval": True,  # Enable prolonged evaluation
        "eval_steps": 500,  # Number of timesteps to use for prolonged evaluation
    },
    "optimizer": {
        "grad_clip_value": 1.0,
        "lr": 0.001,
        "momentum": 0.0,
        "name": "RMSprop",
        "weight_decay": 0.0,
    },
    "task": {"T": 784, "name": "sequential_mnist"},
    "test": {"batch_size": 100},
    "train": {"batch_size": 100, "n_epochs": 100},
    "dataset_type": "binary_mnist",  # Indicates using binary classification
    "binary_digits": [4, 9],  # Digits to use for binary classification
    "plot_outputs": True,  # Enable output plotting during evaluation
}
