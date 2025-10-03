import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        self.hidden_size = hidden_size
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(self.hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x:torch.Tensor):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=True)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        output = self.gamma * x_normalized + self.beta

        return output


def test_ln():
    # 创建测试输入
    torch.manual_seed(42)
    batch_size = 1
    seq_len = 1
    hidden_dim = 128
    x = torch.randn(batch_size, seq_len, hidden_dim)  # 设置非零均值和较大方差

    x_mean = x.mean(dim=-1).item()
    x_var = x.var(dim=-1, unbiased=True).item()

    print(f"mean = {x_mean:6f}, var = {x_var: 6f}")

    layer_norm = LayerNorm(hidden_dim)
    output = layer_norm(x)
    output_mean = output.mean(dim=-1).item()
    output_var = output.var(dim=-1, unbiased=True).item()

    print(f"output mean: {output_mean: 6f}, output var: {output_var: 6f}")

if __name__ == '__main__':
    test_ln()
