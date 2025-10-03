import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, hidden_dim, eps=1e-6):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(self.hidden_dim))

    def forward(self, x:torch.Tensor):

        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        x_normalized = x / rms

        output = self.gamma * x_normalized

        return output

def test_rmsnorm():
    torch.manual_seed(42)
    batch_size = 1
    seq_len = 1
    hidden_dim = 128

    x = torch.randn(batch_size, seq_len, hidden_dim)
    x_mean = x.mean(dim=-1).item()
    x_var = x.var(dim=-1, unbiased=True).item()
    print(f"mean = {x_mean:6f}, var = {x_var: 6f}")

    rms_norm = RMSNorm(hidden_dim)
    output = rms_norm(x)

    output_mean = output.mean(dim=-1).item()
    output_var = output.var(dim=-1, unbiased=True).item()

    print(f"output mean: {output_mean: 6f}, output var: {output_var: 6f}")

if __name__=='__main__':
    test_rmsnorm()


