import torch
import torch.nn as nn
import math

class PositionalEmbedding(nn.Module):
    def __init__(self, hidden_size, max_len):
        super().__init__()

        # position: [max_len, 1]
        position = torch.arange(max_len).unsqueeze(1).float()

        # div_termL [hidden_size//2, ]
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * (-math.log(10000.) / hidden_size))
        pe = torch.zeros(max_len, hidden_size)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.pe[:seq_len, :].unsqueeze(0)

        return x


def test_pe():
    batch_size = 64
    max_len = 512
    hidden_dim = 1024
    seq_len = 128

    x = torch.randn(batch_size, seq_len, hidden_dim)
    positional_embedding = PositionalEmbedding(hidden_size=hidden_dim, max_len=max_len)

    output = positional_embedding(x)
    print(f"Input size :{x.shape}")
    print(f"Output size: {output.shape}")

if __name__ == '__main__':
    test_pe()

