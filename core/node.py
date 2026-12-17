"""Structure-preserving Neural ODE (written by notebooks/ode.ipynb).

The network never outputs dT/dt.  It outputs the coefficients of the same heat
network: 14 conductances (6 internal edges of the complete 4-node graph plus a
coolant and an ambient path for every node) and 4 heat sources, all made
positive by softplus.  A = -C^{-1}(L + G_b) is therefore stable by construction.
"""
import torch
from torch import nn
from torch.nn import functional as Fn

EDGES = [(i, j) for i in range(4) for j in range(i + 1, 4)]


class NeuralODE(nn.Module):
    def __init__(self, mean, std, width=32):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float64)); self.register_buffer('std', torch.as_tensor(std, dtype=torch.float64))
        self.net = nn.Sequential(nn.Linear(len(mean), width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, 18))
        nn.init.normal_(self.net[-1].weight, std=.02); nn.init.constant_(self.net[-1].bias, -1.)
        self.log_capacity = nn.Parameter(torch.zeros(3))
        inc = torch.zeros(len(EDGES), 4)
        for e, (i, j) in enumerate(EDGES): inc[
            e, i], inc[e, j] = 1.0, -1.0
        self.register_buffer('inc', inc)
        self.double()                                   # float64 throughout, like the solver

    def coefficients(self, u):
        raw = self.net((u - self.mean) / self.std)   #不看温度，保证全局线性
        g = (Fn.softplus(raw[..., :14]) + 1e-5) * .002   #热量不能倒流
        p = Fn.softplus(raw[..., 14:]) * .06
        C = torch.cat((torch.exp(self.log_capacity), torch.ones(1, dtype=self.log_capacity.dtype)))  #保证热容量为正常数
        return C, g[..., :6], g[..., 6:].reshape(*u.shape[:-1], 4, 2), p

    def system(self, u):
        C, g, gb, p = self.coefficients(u)
        K = torch.einsum('...e,ei,ej->...ij', g, self.inc, self.inc) + torch.diag_embed(gb.sum(-1))  #能量守恒
        A = -K / C[:, None]
        b = (p + (gb * u[..., :2].unsqueeze(-2)).sum(-1)) / C        # u[...,0] = T_a, u[...,1] = T_c
        return A, b, C
