import torch
import torch.nn as nn

class MultiheadAttention(nn.Module):
    def __init__(self, hidden_dim, num_head, dropout = 0.1):
        super().__init__()
        assert hidden_dim % num_head == 0, "hidden_dim should be specific devided by num_head"
        self.hidden_dim = hidden_dim
        self.num_head = num_head
        self.head_dim = self.hidden_dim // self.num_head
        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.olinear = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, casual_mask=None, pad_mask=None, past_key=None, past_value=None, use_cache=True):
        B = q.size(0)

        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        query = query.contiguous().view(B, -1, self.num_head, self.head_dim).transpose(1,2)
        key = key.contiguous().view(B, -1, self.num_head, self.head_dim).transpose(1,2)
        value = value.contiguous().view(B, -1, self.num_head, self.head_dim).transpose(1,2)

        attn_score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.hidden_dim, dtype=float))

        if casual_mask is not None:
            if casual_mask.dim() == 2:
                casual_mask = casual_mask.unsqueeze(0).unsqueeze(0)
            attn_score = attn_score.masked_fill(~casual_mask, 1e-9)

        attn_probs = torch.softmax(attn_score, dim=-1)
        attn_probs = self.dropout(attn_probs)

        attn_output = torch.matmul(attn_probs, value)  # [B,h_num,seq,h_dim]
        attn_output = attn_output.transpose(1,2).contiguous().view(B, -1, self.num_head * self.head_dim)

        output = self.olinear(attn_output)

        return output

class MQA(nn.Module):
    def __init__(self, d_model, num_head, dropout=0.1):
        super().__init__()

        assert d_model % num_head == 0, "d_model should be specific devided by num_head"

        self.d_model = d_model
        self.num_head = num_head
        self.head_dim = self.d_model // self.num_head

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.head_dim)
        self.v_proj = nn.Linear(self.d_model, self.head_dim)

        self.dropout = nn.Dropout(dropout)
        self.o_linear = nn.Linear(self.d_model, self.d_model)

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, mask=None):

        B = q.size(0)
        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        query = query.contiguous().view(B, -1, self.num_head, self.head_dim).transpose(1,2)
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)

        attn_score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.d_model, dtype=float))

        if mask is not None:
            attn_score += mask*1e-9

        attn_probs = torch.softmax(attn_score, dim=-1)
        attn_output = torch.matmul(attn_probs, value)

        output = attn_output.transpose(1,2).contiguous().view(B, -1 , self.d_model)
        output = self.o_linear(output)

        return output

class GQA(nn.Module):
    def __init__(self, d_model, num_head, group_num, dropout=0.1):
        super().__init__()

        assert d_model % num_head == 0, "d_model should be specific devided by num_head"
        assert num_head % group_num == 0, "num_head should be specific devided by group_num"

        self.d_model = d_model
        self.num_head = num_head
        self.group_num = group_num
        self.group_size = self.num_head // self.group_num
        self.head_dim = self.d_model // self.num_head

        self.dropout = nn.Dropout(dropout)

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
        key = key.view(B, -1, self.group_num, self.head_dim).transpose(1,2)
        value = value.view(B, -1, self.group_num, self.head_dim).transpose(1,2)

        # [B, g_num, seq, h_dim] -> [B,g_num,1,seq,h_dim] -> [B,g_num,g_size,seq,h_dim] -> [b,h_num,seq,h_dim]
        key = key.unsqueeze(2).expand(-1,-1,self.group_size,-1,-1).contiguous().view(B, self.num_head, -1, self.head_dim)
        value = value.unsqueeze(2).expand(-1,-1,self.group_size,-1,-1).contiguous().view(B, self.num_head, -1, self.head_dim)

        attn_score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.d_model, dtype=float))

        if mask is not None:
            attn_score += mask * 1e-9

        attn_probs = torch.softmax(attn_score, dim=-1)
        attn_probs = self.dropout(attn_probs)

        attn_output = torch.matmul(attn_probs, value)
        output = attn_output.transpose(1,2).contiguous().view(B, -1, self.d_model)

        output = self.o_linear(output)

        return output

def test():
    batch_size = 128
    d_model = 1024
    seq_len = 512
    num_head = 8

    query = torch.randn(batch_size, seq_len, d_model)
    key = torch.randn(batch_size, seq_len, d_model)
    value = torch.randn(batch_size, seq_len, d_model)
    mha = MultiheadAttention(hidden_dim=d_model, num_head=num_head)
    mqa = MQA(d_model=d_model, num_head=num_head)
    gqa = GQA(d_model=d_model, num_head=num_head, group_num=2)

    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()

    # output = mha(query, key, value)
    # output = mqa(query, key, value)
    output = gqa(query, key, value)

    print(f"Query shape: {query.shape}")
    print(f'Key shape: {key.shape}')
    print(f"Value shape: {value.shape}")
    print(f'MHA output shape: {output.shape}')


if __name__ == '__main__':
    test()
