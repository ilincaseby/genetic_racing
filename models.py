import torch.nn as nn

class CarMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Tanh()
        )
        self.input_dim = input_dim
        self.output_dim = output_dim
    def forward(self, x):
        return self.net(x)

class CarCNN(nn.Module):
    def __init__(self, w_h, c, c_1, c_2, output_dim, kernel_size=3, padding = 0, stride = 2):
        super().__init__()
        output_h_w = int((((int(((w_h - kernel_size + 2 * padding) / stride) + 1)) - kernel_size + 2 * padding) / stride) + 1)
        self.net = nn.Sequential(
            nn.Conv2d(c, c_1, kernel_size, stride=stride, padding=padding),
            nn.GELU(),
            nn.Conv2d(c_1, c_2, kernel_size, stride=stride, padding=padding),
            nn.GELU(),
            nn.Flatten(start_dim=0, end_dim=-1),
            nn.Linear(c_2 * output_h_w * output_h_w, 128),
            nn.LeakyReLU(),
            nn.Linear(128, output_dim),
            nn.Tanh()
        )
        self.w_h = w_h
        self.c = c
        self.c_1 = c_1
        self.c_2 = c_2
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
    
    def forward(self, x):
        return self.net(x)

class CarLSTM(nn.Module):
    def __init__(self, w_h, c, c_1, c_2, output_dim, hidden_size, num_layers=1, kernel_size=3, padding = 0, stride = 2):
        super().__init__()
        self.w_h = w_h
        self.c = c
        self.c_1 = c_1
        self.c_2 = c_2
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        output_h_w = int((((int(((w_h - kernel_size + 2 * padding) / stride) + 1)) - kernel_size + 2 * padding) / stride) + 1)
        self.conv_net = nn.Sequential(
            nn.Conv2d(c, c_1, kernel_size, stride=stride, padding=padding),
            nn.GELU(),
            nn.Conv2d(c_1, c_2, kernel_size, stride=stride, padding=padding),
            nn.GELU(),
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.Linear(c_2 * output_h_w * output_h_w, 128),
            nn.LeakyReLU(),
            nn.Linear(128, hidden_size)
        )
        
        self.lstm_net = nn.Sequential(
            nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.LeakyReLU(),
            nn.Linear(64, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        # x => b, seq_length, c, h, w
        batch_size, seq_length, c, h, w = x.shape
        y = x.reshape(batch_size * seq_length, c, h, w)
        # batch_size * seq_length, hidden_size
        encoded = self.conv_net(y)
        lstm_input = encoded.reshape(batch_size, seq_length, self.hidden_size)
        # batch_size, seq_length, hidden_size
        lstm_output, _ = self.lstm_net(lstm_input)
        return self.mlp(lstm_output[0, -1, :])
