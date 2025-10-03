import torch
import torch.nn as nn

class GQA(nn.Module):
    def __init__(self, d_model, num_head, group_size=2, dropout=0.1):
        super().__init__()

        assert d_model % num_head == 0, "d_model must be specific divied by num_head"
        assert num_head % group_size == 0, "num_head should be specific devided by group_size"
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        self.num_head = num_head
        self.group_size = group_size
        self.group_num = self.num_head // self.group_size
        self.head_dim = self.d_model // self.num_head

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.group_num * self.head_dim)
        self.v_proj = nn.Linear(self.d_model, self.group_num * self.head_dim)

        self.o_linear = nn.Linear(self.d_model, self.d_model)

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, mask=None):

        B = q.size(0)

        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        query = query.view(B, -1, self.num_head, self.head_dim).transpose(1,2)

        # [B, seq, g_num * d_k] -> [B, g_num, seq, d_k]
        key = key.view(B, -1, self.group_num, self.head_dim).transpose(1,2)
        # [B, g_num, seq, d_k] -> [B, g_num, g_size, seq, d_k] -> [B, g_num * g_size, seq, d_k]
        key = key.unsqueeze(2).expand(-1, -1, self.group_size, -1, -1).contiguous().view(B, self.group_num * self.group_size, -1, self.head_dim)
        value = value.view(B, -1, self.group_num, self.head_dim).transpose(1,2)
        value = value.unsqueeze(2).expand(-1, -1, self.group_size, -1, -1).contiguous().view(B, self.group_num * self.group_size, -1, self.head_dim)

        # [B,h_num,seq,d_k] * [B,g_size*g_num,d_k,seq] -> [B,h_num,seq,seq]
        score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.d_model))

        if mask is not None:
            score += mask * 1e-9
        # [B,h_num,seq,seq]
        attn_probs = torch.softmax(score, dim=-1)
        attn_probs = self.dropout(attn_probs)

        attn_output = torch.matmul(attn_probs, value) # [B,h_num,seq,d_k]

        output = attn_output.transpose(1,2).contiguous().view(B, -1, self.num_head * self.head_dim)

        output = self.o_linear(output)

        return output

def test_gqa():

    batch_size = 128
    seq_len = 512
    hidden_dim = 1024
    num_head = 8
    g_size = 2

    gqa = GQA(d_model=hidden_dim,num_head=num_head, group_size=g_size)

    hidden_state = torch.randn(batch_size, seq_len, hidden_dim)

    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    outpu = gqa(hidden_state, hidden_state, hidden_state)

    print(f"Hidden state shap: {hidden_state.shape}")
    print(f"GQA output shap: {outpu.shape}")

if __name__ == '__main__':
    test_gqa()
