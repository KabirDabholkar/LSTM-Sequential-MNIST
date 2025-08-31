# Configuration for 10-class MNIST classification with prolonged evaluation
config = {
    "criterion": {"name": "CrossEntropyLoss"},
    "model": {
        "input_size": 1,
        "hidden_size": 128,
        "output_size": 10,  # 10 classes for all MNIST digits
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
    "test": {"batch_size": 1024},
    "train": {"batch_size": 100, "n_epochs": 100},
    "dataset_type": "full_mnist",  # Indicates using all 10 digits
    "plot_outputs": True,  # Enable output plotting during evaluation
}
