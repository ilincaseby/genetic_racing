import math
import torch
import torch.nn as nn

class LatentToGenomDecoderMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        hidden_input = ((input_dim - 1 + 8 + 1) - 1 + 8 + 1) * 16
        self.net = nn.Sequential(
            nn.ConvTranspose1d(1, 8, 9),
            nn.ConvTranspose1d(8, 16, 9),
            nn.GELU(),
        )
        self.net_to_genom = nn.Linear(hidden_input, output_dim)
    def forward(self, x):
        return self.net_to_genom(torch.flatten(self.net(x)))

# class LatentToGenomDecoderLSTM(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.ConvTranspose1d(1, 256, 9),
#             nn.LeakyReLU(),
#             nn.ConvTranspose1d(256, 1024, 9),
#             nn.LeakyReLU(),
#             nn.ConvTranspose1d(1024, 2182, 9),
#             nn.LeakyReLU(),
#         )
#         self.output_dim = output_dim

#     def forward(self, x):
#         return torch.flatten(self.net(x))[:self.output_dim]

# class LatentToGenomDecoderCNN(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super().__init__()
#         self.output_dim = output_dim
#         self.net = nn.Sequential(
#             nn.ConvTranspose1d(1, 256, 9),
#             nn.LeakyReLU(),
#             nn.ConvTranspose1d(256, 512, 9),
#             nn.LeakyReLU(),
#             nn.ConvTranspose1d(512, 952, 9),
#             nn.LeakyReLU(),
#         )

#     def forward(self, x):
#             return torch.flatten(self.net(x))[:self.output_dim]

class LatentToGenomDecoderCNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.output_dim = output_dim
        out_channels = math.ceil(output_dim / (input_dim + 8))
        self.net = nn.Sequential(
            nn.ConvTranspose1d(1, out_channels, 9),
        )
        self.magnify_params()
        
    def magnify_params(self, alpha=50.6):
        for params in self.net.parameters():
            clone_param = params.detach().clone() * alpha
            params.copy_(clone_param)

    def forward(self, x):
            return torch.flatten(self.net(x))[:self.output_dim]

class LatentToGenomDecoderLSTM(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.ConvTranspose1d(1, 2182, 9),
        )
        self.magnify_params()
        
    def magnify_params(self, alpha=76.7):
        for params in self.net.parameters():
            clone_param = params.detach().clone() * alpha
            params.copy_(clone_param)

    def forward(self, x):
            return torch.flatten(self.net(x))[:self.output_dim]