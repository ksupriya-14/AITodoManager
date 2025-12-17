import numpy as np


class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        # Initialize weights
        self.W_x = np.random.randn(hidden_size, input_size)
        self.W_h = np.random.randn(hidden_size, hidden_size)
        self.W_y = np.random.randn(output_size, hidden_size)

        # Initialize biases
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

        # Initialize hidden state
        self.h_t = np.zeros((hidden_size, 1))

    def step(self, x_t):
        # Compute hidden state
        self.h_t = np.tanh(np.dot(self.W_x, x_t) + np.dot(self.W_h, self.h_t) + self.b_h)

        # Compute output
        o_t = np.dot(self.W_y, self.h_t) + self.b_y

        return o_t, self.h_t

    def forward(self, inputs):
        # Forward pass for all time steps
        outputs = []
        for x_t in inputs:
            o_t, h_t = self.step(x_t)
            outputs.append(o_t)
        return outputs


# Define input sequence (e.g., 5 time steps, input size 3)
inputs = [np.random.randn(3, 1) for _ in range(5)]

# Create an RNN with input size 3, hidden size 4, and output size 2
rnn = SimpleRNN(input_size=3, hidden_size=4, output_size=2)

# Forward pass
outputs = rnn.forward(inputs)

# Print the outputs
for i, output in enumerate(outputs):
    print(f"Time step {i+1}, Output: \n{output}\n")

