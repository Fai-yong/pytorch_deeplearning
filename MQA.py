import torch.nn as nn
import torch


class MQA(nn.Module):
    def __init__(self, d_model, num_head):
        super().__init__()

        assert d_model % num_head == 0, "d_model should be exact divide by num_head"

        self.num_head = num_head
        self.d_model = d_model
        self.head_dim = self.d_model // self.num_head

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.head_dim)
        self.v_proj = nn.Linear(self.d_model, self.head_dim)

        self.o_linear = nn.Linear(self.d_model, self.d_model)

    def forward(self, q, k, v, mask=None):

        B = q.size(0)

        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        # [B, seq, d_model] -> [B, h_num, seq, d_k]
        query = query.contiguous().view(B, self.num_head, -1, self.head_dim)

        # [B, seq, d_k] -> [B, 1, seq, d_k]
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)

        # auto broadcast for key: [B,h_num,seq,d_k] * [B,1,d_k,seq] -> [B,h_num,seq,seq]
        score = torch.matmul(query, key.transpose(-1, -2)) / torch.sqrt(torch.tensor(self.d_model))

        if mask is not None:
            score += mask * 1e-9

        attn_probs = torch.softmax(score, dim=-1)
        # value:[B,1,seq,d_k]
        # [B,h_num,seq,seq] * [B,1,seq,d_k] -> [B,h_num,seq,d_k]
        output = torch.matmul(attn_probs, value)
        output = output.transpose(1,2).contiguous().view(B,-1,self.num_head * self.head_dim) # [B,seq,d_model]

        output = self.o_linear(output)
        return output

def test_mqa():
    batch_size = 128
    seq_len = 512
    d_model = 1024
    num_head = 8

    hidden_state = torch.randn(batch_size, seq_len, d_model)
    mqa = MQA(d_model=d_model, num_head=num_head)

    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    output = mqa(hidden_state, hidden_state, hidden_state, mask)

    print(f"Hidden state shape: {hidden_state.shape}")
    print(f"MHA output shape: {output.shape}")

if __name__ == '__main__':
    test_mqa()







