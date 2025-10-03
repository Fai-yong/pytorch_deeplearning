import torch
import torch.nn as nn

# attention = nn.MultiheadAttention()

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_head, dropout =0.1):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.num_head = num_head
        self.dropout = nn.Dropout(dropout)

        # assert hidden_dim % head_num == 0, "hidden_dim must be divisible by head_num"
        assert self.d_model % self.num_head == 0, "hidden_dim must be divisible by head_num"

        self.head_dim = self.d_model // self.num_head

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)

        self.out_proj = nn.Linear(self.d_model,self.d_model)

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor, mask=None):

        assert q.size(0) == k.size(0) and q.size(0) == v.size(0), "Batch size not equal"
        assert self.d_model == q.size(-1) and self.d_model == k.size(-1) and self.d_model == v.size(-1), "dimension not equal to d_model"
        B = q.size(0)
        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        # [B, seq, d_model] -> [B, num_head, seq, head_dim]
        query = query.view(B, -1, self.num_head, self.head_dim).transpose(1,2)
        key = key.view(B, -1, self.num_head, self.head_dim).transpose(1,2)
        value = value.view(B, -1, self.num_head, self.head_dim).transpose(1,2)

        # [B,num_h,seq,h_dim] * [B,num_h,h_dim,seq] -> [B,num_h,seq,seq]
        attn_score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.d_model))

        if mask is not None:
            attn_score += mask * 1e-9

        attention_probs = torch.softmax(attn_score, dim=-1)
        attention_probs = self.dropout(attention_probs)

        # [B,h_num,seq,seq] * [B,h_num,seq,h_dim] -> [B,h_num,seq,h_dim] -> [B,seq,h_num,h_dim]
        attn_output = torch.matmul(attention_probs, value).transpose(1,2)

        # [B,seq,h_num,h_dim] -> [B,seq,h_num*head_dim]
        output = attn_output.contiguous().view(B,-1,self.num_head * self.head_dim)

        output = self.out_proj(output)

        return output

class MHAkvcache(nn.Module):
    def __init__(self, d_model, num_head):
        super().__init__()

        self.d_model = d_model
        self.num_head = num_head

        assert d_model % num_head == 0, "d_model should be exact divide by num_head"

        self.head_dim = self.d_model / num_head

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)

        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def forward(self, q, k, v, casual_mask=None, pad_mask=None, past_key=None, past_value=None, use_cache=True):
        B, s_curr = q.size(0), q.size(1)
        query = self.q_proj(q)
        key = self.k_proj(k)
        value = self.v_proj(v)

        # query:[B,1,d_model] -> [B,1,h_num,d_k] -> [B,h_num,1,d_k]
        query = query.view(B, self.num_head, -1, self.head_dim).transpose(1,2)
        key = key.view(B, self.num_head, -1, self.head_dim).transpose(1,2)
        value = value.view(B, self.num_head, -1, self.head_dim).transpose(1,2)

        #
        if past_key is not None and past_value is not None:
            key = torch.cat(past_key, key, dim=2)
            value = torch.cat(past_value, value)

        # S_past + S_curr
        s_total = key.size(2)
        # queyr: [B,h_num,1,d_k]
        # key: [B,h_num,k+1,d_k]
        # score:[B,h_num,1,k+1]
        score = torch.matmul(query, key.transpose(-1,-2)) / torch.sqrt(torch.tensor(self.d_model))

        if casual_mask is not None:
            if casual_mask.dim() == 2:
                casual_mask = casual_mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(~casual_mask, 1e-9)

        if pad_mask is not None:
            # [B, s_total] -> [B, 1, s_curr, s_total]
            pad_mask = pad_mask.unsqueeze(1).unsqueeze(1)
            scores = score.masked_fill(~pad_mask.bool(), 1e-9)

        attn_probs = torch.softmax(score, dim=-1)
        # [B,h_num,1,k+1] * [B,h_num,k+1,d_k] -> [B,h_num,1,d_k]
        output = torch.matmul(attn_probs, value).transpose(1,2)

        output.contiguous().view(B, -1, self.num_head * self.head_dim)
        output = self.out_proj(output)

        if use_cache:
            return output, (key, value)
        else:
            return output

def test_mha():

    batch_size = 128
    seq_len = 512
    d_model = 1024

    query = torch.randn(batch_size,seq_len,d_model)
    key = torch.randn(batch_size,seq_len,d_model)
    value = torch.randn(batch_size,seq_len,d_model)

    mha = MultiHeadAttention(d_model=d_model, num_head=8)
    mask = torch.triu(torch.ones(seq_len,seq_len), diagonal=1).bool()

    output = mha(query, key, value, mask)

    print(f"Query shape: {query.shape}")
    print(f'Key shape: {key.shape}')
    print(f"Value shape: {value.shape}")
    print(f'MHA output shape: {output.shape}')

if __name__ == "__main__":
    test_mha()
