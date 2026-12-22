import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Args:
            x: (B, seq_len, d_model)
        Returns:
            output: (B, seq_len, d_model)
        """
        B, L, _ = x.size()

        Q = self.W_q(x) 
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)  # (B, H, L, d_k)
        output = output.transpose(1, 2).contiguous().view(B, L, self.d_model)
        output = self.W_o(output)
        return output


class MultiHeadCrossAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):

        B, seq_len_q, _ = query.size()
        seq_len_kv = key.size(1)

        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        Q = Q.view(B, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, seq_len_kv, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, seq_len_kv, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, V)
        output = output.transpose(1, 2).contiguous().view(B, seq_len_q, self.d_model)
        output = self.W_o(output)
        return output


class FeedForwardNetwork(nn.Module):

    def __init__(self, d_model, ffn_dim, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class FAMMLayer(nn.Module):

    def __init__(self, d_model, num_heads, ffn_dim, dropout=0.1):
        super().__init__()

        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)

        self.cross_attn_tv = MultiHeadCrossAttention(d_model, num_heads, dropout)  # t↔v
        self.cross_attn_ta = MultiHeadCrossAttention(d_model, num_heads, dropout)  # t↔a
        self.cross_attn_va = MultiHeadCrossAttention(d_model, num_heads, dropout)  # v↔a

        self.ffn_t = FeedForwardNetwork(d_model, ffn_dim, dropout)
        self.ffn_v = FeedForwardNetwork(d_model, ffn_dim, dropout)
        self.ffn_a = FeedForwardNetwork(d_model, ffn_dim, dropout)

        self.norm_t1 = nn.LayerNorm(d_model)
        self.norm_v1 = nn.LayerNorm(d_model)
        self.norm_a1 = nn.LayerNorm(d_model)

        self.norm_t2 = nn.LayerNorm(d_model)
        self.norm_v2 = nn.LayerNorm(d_model)
        self.norm_a2 = nn.LayerNorm(d_model)

        self.norm_t3 = nn.LayerNorm(d_model)
        self.norm_v3 = nn.LayerNorm(d_model)
        self.norm_a3 = nn.LayerNorm(d_model)

        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, t, v, a):

        t = self.norm_t1(t + self.dropout_layer(self.self_attn(t)))
        v = self.norm_v1(v + self.dropout_layer(self.self_attn(v)))
        a = self.norm_a1(a + self.dropout_layer(self.self_attn(a)))

        t_cross_v = self.cross_attn_tv(t, v, v)
        v_cross_t = self.cross_attn_tv(v, t, t)

        t_cross_a = self.cross_attn_ta(t, a, a)
        a_cross_t = self.cross_attn_ta(a, t, t)

        v_cross_a = self.cross_attn_va(v, a, a)
        a_cross_v = self.cross_attn_va(a, v, v)

        t = self.norm_t2(t + self.dropout_layer(t_cross_v + t_cross_a))
        v = self.norm_v2(v + self.dropout_layer(v_cross_t + v_cross_a))
        a = self.norm_a2(a + self.dropout_layer(a_cross_t + a_cross_v))

        t = self.norm_t3(t + self.dropout_layer(self.ffn_t(t)))
        v = self.norm_v3(v + self.dropout_layer(self.ffn_v(v)))
        a = self.norm_a3(a + self.dropout_layer(self.ffn_a(a)))

        return t, v, a


class FAMM(nn.Module):

    def __init__(self, d_model=256, num_heads=8, ffn_dim=1024, num_layers=6, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            FAMMLayer(d_model, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.num_layers = num_layers

    def forward(self, t, v, a):
        for layer in self.layers:
            t, v, a = layer(t, v, a)
        return t, v, a
