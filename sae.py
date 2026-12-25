from torch import nn
from torch.nn import functional as F
import torch


class TopKSAE(nn.Module):

    def __init__(self, d, m, k):
        super().__init__()
        self.d = d
        self.m = m
        self.k = k

        W = torch.randn(m, d)
        W = F.normalize(W, dim=1) 
        self.W_enc = nn.Parameter(W.T)
        self.W_dec = nn.Parameter(W.clone())
        self.b_enc = nn.Parameter(torch.zeros(m))

    def encode(self, x):
        z =  x @ self.W_enc + self.b_enc
        z = F.relu(z)

        values, indices = z.topk(self.k, dim=-1)

        sparse = torch.zeros_like(z)
        sparse.scatter_(-1, indices, values)


        return sparse


    def decode(self, z):
        return z @ self.W_dec

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.copy_(
            F.normalize(self.W_dec, dim=1)
        )