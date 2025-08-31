import torch
import torch.nn as nn
import math


class LSTMWithLinearLayer(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, use_prolonged_eval: bool = False, eval_steps: int = 500):
        super().__init__()
        
        self.use_prolonged_eval = use_prolonged_eval
        self.eval_steps = eval_steps

        self._rnn = nn.LSTM(input_size, hidden_size)
        # self._rnn = nn.GRU(input_size, hidden_size)
        self._linear = nn.Linear(hidden_size, output_size)
        # Scale the linear layer weights by 1/sqrt(hidden_size)
        with torch.no_grad():
            self._linear.weight.data /= torch.sqrt(torch.tensor(hidden_size, dtype=torch.float))

    def forward(self, x_t: torch.Tensor):
        if self.use_prolonged_eval:
            # Get the original sequence length and batch size
            seq_len, batch_size, input_dim = x_t.shape
            
            # Create zero padding for eval_steps
            zeros = torch.zeros(self.eval_steps, batch_size, input_dim, device=x_t.device, dtype=x_t.dtype)
            
            # Concatenate original sequence with zeros
            extended_input = torch.cat([x_t, zeros], dim=0)  # Shape: (seq_len + eval_steps, batch_size, input_dim)
            
            # Process the extended sequence through LSTM
            rnn_out, _ = self._rnn(extended_input)
            
            # Apply the readout layer to all timesteps
            outputs = self._linear(rnn_out)  # Shape: (seq_len + eval_steps, batch_size, output_size)
            
            # Return the full sequence outputs and the number of eval steps
            return outputs, self.eval_steps
        else:
            # Original behavior: use only the last timestep
            _, (h_t, _) = self._rnn(x_t)
            # _, h_t = self._rnn(x_t)
            # Return the same format as the original code
            return self._linear(h_t)
