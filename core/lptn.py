"""Improved 4-node physical thermal network (written by notebooks/lptn.ipynb).

    C dT/dt = -(L(w) + G_b(w)) T + p(u) + g_c T_c + g_a T_a,      C_w = 1

nodes 0 pm, 1 yoke, 2 tooth, 3 winding.  Every parameter is positive and lives
inside a physical interval through a log-sigmoid map, so no path can be
'switched off' by a hard bound and no capacity can collapse.
"""
import math
import torch
from torch import nn
from .data import F

F64 = torch.float64
ALPHA_CU = 0.00393          # 1/K, annealed copper at 20 degC (IEC 60028)

# name: (initial value, lower, upper, group, LaTeX)
SPEC = {
    # capacities, J/K  热容比  C_w = 1, 相对
    'C_pm': (5.0, 0.2, 20.0, 'capacity', r'C_{pm}/C_w'),
    'C_y': (2.0, 0.2, 20.0, 'capacity', r'C_y/C_w'),
    'C_t': (1.0, 0.5, 5.0, 'capacity', r'C_t/C_w'),
    # internal conductances, 1/s  内部热导
    'g_pt': (1e-3, 1e-6, 0.5, 'conductance', r'g_{pt}'),      # air gap, convective
    'g_pw': (5e-4, 1e-6, 0.5, 'conductance', r'g_{pw}'),      # end space, convective
    'g_ty': (3e-2, 1e-6, 0.5, 'conductance', r'g_{ty}'),      # iron, solid
    'g_tw': (2e-2, 1e-6, 0.5, 'conductance', r'g_{tw}'),      # slot insulation, solid
    'g_yw': (1e-3, 1e-6, 0.5, 'conductance', r'g_{yw}'),      # slot bottom, solid
    # boundary conductances, 1/s  外部热导
    'g_yc': (2e-2, 1e-6, 0.5, 'boundary', r'g_{yc}'),         # water jacket
    'g_tc': (1e-3, 1e-6, 0.5, 'boundary', r'g_{tc}'),
    'g_wc': (5e-4, 1e-6, 0.5, 'boundary', r'g_{wc}'),         # end winding -> housing, convective
    'g_pc': (5e-4, 1e-6, 0.5, 'boundary', r'g_{pc}'),         # rotor -> shaft -> housing, convective
    'g_pa': (8e-4, 1e-6, 0.5, 'boundary', r'g_{pa}'),         # rotor -> inner air, convective
    'g_wa': (5e-4, 1e-6, 0.5, 'boundary', r'g_{wa}'),         # end winding -> air, solid+radiation
    # speed enhancement, 1/krpm^gamma  对流增强
    'k_pt': (1.0, 1e-4, 20.0, 'speed', r'k_{pt}'),
    'k_pw': (0.1, 1e-4, 20.0, 'speed', r'k_{pw}'),
    'k_pc': (0.1, 1e-4, 20.0, 'speed', r'k_{pc}'),
    'k_wc': (0.1, 1e-4, 20.0, 'speed', r'k_{wc}'),
    'k_pa': (1.0, 1e-4, 20.0, 'speed', r'k_{pa}'),
    # losses, K/s (divided by C_w)  模块损耗
    'a_cu': (7e-2, 1e-6, 1.0, 'loss', r'a_{cu}'),             # DC copper  I^2
    'a_cuac': (1e-3, 1e-7, 1.0, 'loss', r'a_{cu,ac}'),        # AC copper (skin/proximity)  I^2 w^2
    'a_th': (5e-3, 1e-7, 1.0, 'loss', r'a_{t,h}'),            # tooth hysteresis  V^2/(w+0.5)
    'a_te': (5e-3, 1e-7, 1.0, 'loss', r'a_{t,e}'),            # tooth eddy  V^2
    'a_tI': (1e-2, 1e-7, 1.0, 'loss', r'a_{t,I}'),            # tooth slot harmonics  I^2 w
    'a_yh': (2e-3, 1e-7, 1.0, 'loss', r'a_{y,h}'),            # yoke hysteresis
    'a_ye': (2e-3, 1e-7, 1.0, 'loss', r'a_{y,e}'),            # yoke eddy
    'a_p2': (5e-3, 1e-7, 1.0, 'loss', r'a_{pm,2}'),           # magnet eddy  w^2
    'a_pI': (1e-2, 1e-7, 1.0, 'loss', r'a_{pm,I}'),           # load harmonics  I^2 w
    'a_pd': (1e-3, 1e-7, 1.0, 'loss', r'a_{pm,d}'),           # field-weakening harmonics  i_d- w
    'a_pu': (1e-3, 1e-7, 1.0, 'loss', r'a_{pm,u}'),           # flux-linked  V^2
}

# 0 永磁体、1 定子轭、2 定子齿、3 绕组
# pytwca 体轭齿烧 冷却液 环境空气
EDGES = [(0, 2, 'g_pt'), (0, 3, 'g_pw'), (2, 1, 'g_ty'), (2, 3, 'g_tw'), (1, 3, 'g_yw')]
CONVECTIVE = {'g_pt': 'k_pt', 'g_pw': 'k_pw', 'g_pc': 'k_pc', 'g_wc': 'k_wc', 'g_pa': 'k_pa'}


class PhysicsLPTN(nn.Module):
    def __init__(self, gamma=0.7, fix_alpha=True, init=None):
        super().__init__()
        self.gamma, self.fix_alpha, self.names = gamma, fix_alpha, list(SPEC)
        lo = torch.tensor([math.log(SPEC[n][1]) for n in self.names], dtype=F64)  # lower bound
        hi = torch.tensor([math.log(SPEC[n][2]) for n in self.names], dtype=F64)  # upper bound
        self.register_buffer('lo', lo); self.register_buffer('span', hi - lo)
        v0 = {n: SPEC[n][0] for n in self.names} | (init or {})
        z = torch.tensor([(math.log(v0[n]) - lo[k]) / (hi[k] - lo[k]) for k, n in enumerate(self.names)], dtype=F64).clamp(1e-4, 1 - 1e-4)
        self.raw = nn.Parameter(torch.log(z / (1 - z)))
        self.alpha_raw = nn.Parameter(torch.zeros((), dtype=F64))          # alpha_eff = ALPHA_CU * sigmoid(.)
        inc = torch.zeros(len(EDGES), 4, dtype=F64)
        for e, (i, j, _) in enumerate(EDGES): inc[e, i], inc[e, j] = 1.0, -1.0
        self.register_buffer('inc', inc)

    def log_params(self):
        return self.lo + self.span * torch.sigmoid(self.raw)

    def params(self):
        return dict(zip(self.names, torch.exp(self.log_params())))

    def alpha(self):
        return torch.tensor(ALPHA_CU, dtype=F64) if self.fix_alpha else ALPHA_CU * torch.sigmoid(self.alpha_raw)

    def conductances(self, w, p):
        wg = w.clamp_min(0) ** self.gamma
        g = {n: p[n] * (1 + p[CONVECTIVE[n]] * wg) 
                if n in CONVECTIVE 
                else p[n].expand_as(w)
             for n in self.names if n.startswith('g_')}
        return g

    def system(self, u, p=None, alpha=None):
        """u (...,10) block features -> A (...,4,4), b (...,4), C (4,).
        p / alpha override the parameters (sensitivity, linear comparison)."""
        p = self.params() if p is None else p
        x = {n: u[..., k] for n, k in F.items()}  # extract variables from input
        
        C = torch.stack([p['C_pm'], p['C_y'], p['C_t'], torch.ones((), dtype=F64)])
        g = self.conductances(x['w'], p)   # counductances, including speed enhancement
        ge = torch.stack([g[n] for *_, n in EDGES], -1)
        K = torch.einsum('...e,ei,ej->...ij', ge, self.inc, self.inc)
        
        zero = torch.zeros_like(x['w'])
        gc = torch.stack([g['g_pc'], g['g_yc'], g['g_tc'], g['g_wc']], -1)
        ga = torch.stack([g['g_pa'], zero, zero, g['g_wa']], -1)  #轭和齿不直接接触环境空气, 置0
        K = K + torch.diag_embed(gc + ga)
        
        alpha = self.alpha() if alpha is None else torch.as_tensor(alpha, dtype=F64)
        cu = p['a_cu'] * x['I2']
        P = torch.stack([
            p['a_p2'] * x['w2'] + p['a_pI'] * x['I2_w'] + p['a_pd'] * x['idn_w'] + p['a_pu'] * x['V2'],
            p['a_yh'] * x['V2_hyst'] + p['a_ye'] * x['V2'],
            p['a_th'] * x['V2_hyst'] + p['a_te'] * x['V2'] + p['a_tI'] * x['I2_w'],
            cu * (1 - 20 * alpha) + p['a_cuac'] * x['I2_w2']], -1)
        
        b = (P + gc * x['Tc'][..., None] + ga * x['Ta'][..., None]) / C
        e_w = torch.zeros(4, 4, dtype=F64); e_w[3, 3] = 1.0
        A = -K / C[:, None] + (alpha * cu)[..., None, None] * e_w      # copper feedback dR/dT (C_w = 1)

        return A, b, C
