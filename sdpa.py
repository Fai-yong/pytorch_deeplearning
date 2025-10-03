import torch
import torch.nn as nn

class ScaleDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, query:torch.Tensor, key:torch.Tensor, value, casual_mask=None, padding_mask=None):

        # B, seq, hidden_dim
        d_k = query.size(-1)
        # [B, seq, h_dim] * [B, h_dim, seq]
        attention_score = torch.matmul(query, key.transpose(-1, -2))
        scale = torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

        # [B, seq, seq]
        attention = attention_score / scale

        # mask: [B, seq]
        if casual_mask is not None:
            attention += casual_mask * 1e-9

        # pad_mask: [B, seq]
        if padding_mask is not None:
            expend_pad_mask = padding_mask.unsqueeze()
            attention_score += padding_mask * 1e-9

        # attention_score: [B, seq, seq]
        # sofmax to seq
        attention_probs = torch.softmax(attention_score, dim=1)
        attention_output = torch.matmul(attention_probs, value)

        return attention_output

def test_attn():
    batch_size = 128
    seq_len = 512
    hidden_size = 1024

    query = torch.randn(batch_size, seq_len, hidden_size)
    key = torch.randn(batch_size, seq_len, hidden_size)
    value = torch.randn(batch_size, seq_len, hidden_size)

    sdpa = ScaleDotProductAttention()
    output = sdpa(query=query, key=key, value=value)

    print(f"Query shape: {query.shape}")
    print(f'Key shape: {key.shape}')
    print(f"Value shape: {value.shape}")
    print(f'SDPA output shape: {output.shape}')

if __name__ == "__main__":
    test_attn()


