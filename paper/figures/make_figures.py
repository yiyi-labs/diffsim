"""Figures of the paper, drawn from the exported results (artifacts/inverse/pipeline.json).

Run from the project root:  .venv/Scripts/python.exe paper/figures/make_figures.py
Writes fig_forecast / fig_physics / fig_forgetting / fig_safety as PDF (vector, editable text) and PNG,
plus the plotted numbers as CSV under paper/figures/source_data/.
"""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

try:                                    # layout gate from the figure QA toolkit, if it is on PYTHONPATH
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SRC = OUT / 'source_data'
SRC.mkdir(exist_ok=True)
D = json.loads((ROOT / 'artifacts/inverse/pipeline.json').read_text(encoding='utf-8'))

mpl.rcParams.update({
    'font.family': ['Arial', 'SimHei'], 'axes.unicode_minus': False,
    'mathtext.default': 'regular', 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 7,
    'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'legend.frameon': False, 'lines.solid_capstyle': 'round',
})
FULL = 6.875                            # two-column text width (in)
INK, GRID = '#272727', '#E6E6E6'
FINAL = D['forecast']['selection']['final']           # the final model is drawn in the emphasis colour, on top
COL = {'neural_ode': '#0F4D92', 'sindy': '#42949E', 'graybox': '#9A9A9A'}
NAME = {'sindy': '物理约束 SINDy', 'neural_ode': '结构保持 Neural ODE', 'graybox': '集总参数热网络'}
ORDER = ['graybox'] + [k for k in ('sindy', 'neural_ode') if k != FINAL] + [FINAL]


def label(ax, s):
    ax.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-30, 3), textcoords='offset points',
                fontsize=8, fontweight='bold', ha='left', va='bottom')


def save(fig, name, **gate):
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig, json_out=str(OUT / f'{name}.alignment.json'), tolerance_pt=1.5,
                                           gutter_tolerance_pt=1.5, strict=True, **gate)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def write_csv(name, header, rows):
    with open(SRC / f'{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ---------------------------------------------------------------- figure: long open-loop forecast
def fig_forecast():
    F = D['forecast']
    def speed_variation(r):                                  # total speed change per hour of driving
        s = np.array(F['curves'][str(r['pid'])]['speed_rpm'])
        return np.abs(np.diff(s)).sum() / (r['duration_min'] / 60)
    pid = max((r for r in F['per_profile'] if r['duration_min'] > 60), key=speed_variation)['pid']   # the most dynamic long run
    c = F['curves'][str(pid)]
    t = np.array(c['time_s']) / 3600
    tu = t[:len(c['current_a'])]
    truth = np.array(c['truth'])
    fig = plt.figure(figsize=(FULL, 3.1))
    gs = fig.add_gridspec(4, 2, width_ratios=[2.05, 1], height_ratios=[.5, .5, 1, 1], hspace=.3, wspace=.22)
    axI, axN, axP, axT = (fig.add_subplot(gs[i, 0]) for i in range(4))
    axH = fig.add_subplot(gs[:, 1])

    axI.plot(tu, c['current_a'], color=INK, lw=.6)
    axI.set(ylabel='I (A)')
    axN.plot(tu, np.array(c['speed_rpm']) / 1000, color=INK, lw=.6)
    axN.set(ylabel='n (krpm)')
    for ax, node, name in ((axP, 0, '永磁体 (°C)'), (axT, 3, '绕组 (°C)')):
        ax.plot(t, truth[:, node], color=INK, lw=1.4, label='实测')
        for k in ORDER:
            ax.plot(t, np.array(c[k])[:, node], color=COL[k], lw=1.1 if k == FINAL else .8, label=NAME[k])
        ax.set_ylabel(name)
    for ax in (axI, axN, axP):
        ax.tick_params(labelbottom=False)
    for ax in (axI, axN, axP, axT):
        ax.set_xlim(0, t[-1]); ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
    axT.set_xlabel('时间 (h)')
    h, l = axP.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', bbox_to_anchor=(.5, .955), ncol=4, handlelength=1.8, columnspacing=1.6)

    edges = np.array(F['horizon_edges_s']) / 3600
    mid = (edges[1:] + edges[:-1]) / 2
    rows = []
    for k in ORDER:
        r = np.array(F['horizon_rmse'][k])[:, 0]              # magnet: the temperature that cannot be measured
        axH.plot(mid, r, color=COL[k], lw=1.3 if k == FINAL else .9, marker='o', ms=3 if k == FINAL else 2.4, label=NAME[k])
        rows += [[k, float(a), float(b)] for a, b in zip(mid, r)]
    axH.set(xlabel='开环预测时长 (h)', ylabel='永磁体 RMSE (°C)', xlim=(0, edges[-1]), ylim=(0, 4.5))
    axH.grid(axis='y', color=GRID, lw=.5); axH.set_axisbelow(True)
    for ax, s in zip((axI, axN, axP, axT, axH), 'abcde'):
        label(ax, s)
    write_csv('fig_forecast_horizon', ['model', 'horizon_mid_h', 'pm_rmse_c'], rows)
    write_csv('fig_forecast_profile', ['time_h', 'current_a', 'speed_rpm', 'pm_truth', 'pm_sindy', 'pm_node', 'pm_lptn',
                                       'w_truth', 'w_sindy', 'w_node', 'w_lptn'],
              [[t[i], c['current_a'][min(i, len(tu) - 1)], c['speed_rpm'][min(i, len(tu) - 1)], truth[i, 0], c['sindy'][i][0],
                c['neural_ode'][i][0], c['graybox'][i][0], truth[i, 3], c['sindy'][i][3], c['neural_ode'][i][3], c['graybox'][i][3]]
               for i in range(len(t))])
    save(fig, 'fig_forecast')
    return pid


# ---------------------------------------------------------------- figure: conductances learned by the Neural ODE
def fig_physics():
    g = D['physics']['node_conductance']
    n = np.array(g['speed_krpm']); med = np.array(g['median']) * 3600; q25 = np.array(g['q25']) * 3600; q75 = np.array(g['q75']) * 3600   # 1/s -> 1/h
    idx = {e: i for i, e in enumerate(g['edges'])}
    rotor = [('pm-t', '永磁体—定子齿', '#0F4D92'), ('pm-y', '永磁体—定子轭', '#3775BA'), ('pm-w', '永磁体—绕组', '#7FA9D6')]
    stator = ['y-t', 'y-w', 't-w']
    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    for e in stator:
        ax.plot(n, med[:, idx[e]], color='#8C8C8C', lw=1.0, marker='o', ms=2.2)
    for e, name, col in rotor:
        i = idx[e]
        ax.fill_between(n, q25[:, i], q75[:, i], color=col, alpha=.15, lw=0)
        ax.plot(n, med[:, i], color=col, lw=1.3, marker='o', ms=2.6)
        ax.text(6.12, med[-1, i], name, color=col, fontsize=6.5, va='center')   # start right of the axes, clear of the grid
    ax.text(3.0, 19.5, '定子内部的三条热导', color='#606060', fontsize=6.5, ha='center', va='bottom')
    ax.set(yscale='log', xlim=(0, 6.0), ylim=(.1, 40), xlabel='转速 (krpm)', ylabel='热导 (1/h)')
    ax.set_yticks([.1, .3, 1, 3, 10, 30]); ax.set_yticklabels(['0.1', '0.3', '1', '3', '10', '30']); ax.minorticks_off()
    ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
    write_csv('fig_physics_conductance', ['speed_krpm'] + [f'{e}_median' for e in g['edges']] + [f'{e}_q25' for e in g['edges']] + [f'{e}_q75' for e in g['edges']],
              [[a] + list(m) + list(lo) + list(hi) for a, m, lo, hi in zip(n, med / 3600, q25 / 3600, q75 / 3600)])
    fig.canvas.draw()
    for ext, kw in (('pdf', {}), ('svg', {}), ('png', {'dpi': 300})):
        fig.savefig(OUT / f'fig_physics.{ext}', bbox_inches='tight', pad_inches=0.02, **kw)
    plt.close(fig)


# ---------------------------------------------------------------- figure: forgetting the initial error
def fig_forgetting():
    cs = D['forecast']['cold_start']
    fg = cs['forgetting']; k = fg['model']
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FULL, 2.15), gridspec_kw={'wspace': .28})
    rows, worst = [], D['stability']['certificates'][k]['worst_rate_per_s']
    for p in fg['profiles']:
        v = np.array(p['V']); tt = np.array(p['t_s']) / 60
        if v[0] <= 0: continue
        keep = (tt <= 120) & (v / v[0] >= 1e-3)          # draw only what lies inside the axes
        axA.plot(tt[keep], v[keep] / v[0], color=COL[k], lw=.7, alpha=.75)
        rows += [[p['pid'], a, b, bb] for a, b, bb in zip(tt, v, p['bound'])]
    tt = np.linspace(0, 120, 200)
    axA.plot(tt, np.exp(worst * tt * 60), color=INK, lw=1.2, ls='--')
    axA.text(70, np.exp(worst * 70 * 60) * 1.35, f'理论上界 exp(−t/τ)\nτ = {-1 / worst / 60:.0f} min', fontsize=6.5, va='bottom', ha='left')
    axA.text(3, 1.6e-3, '10 段测试工况的\n初值误差 V(t)/V(0)', color=COL[k], fontsize=6.5, ha='left', va='bottom')
    axA.set(yscale='log', xlim=(0, 120), ylim=(1e-3, 1.5), xlabel='启动后时间 (min)', ylabel='相对初值误差（' + ('能量范数' if fg['norm'] == 'energy' else '加权范数') + '）')
    axA.set_xticks([0, 30, 60, 90, 120])
    axA.set_yticks([1e-3, 1e-2, 1e-1, 1]); axA.set_yticklabels(['0.001', '0.01', '0.1', '1']); axA.minorticks_off()

    e = np.array(cs['edges_s']) / 60
    mid = (e[1:] + e[:-1]) / 2
    s = cs[k]
    series = [('已知真实初值', s['pm_curve_a'], '#9A9A9A', '--', 's'),
              ('冷启动：开环推算', s['pm_curve_b'], COL[k], '-', 'o'),
              ('冷启动 + 定子测温校正', s['kf']['stator']['pm_curve'], '#B64342', '-', '^')]
    for name, y, col, ls, mk in series:
        axB.plot(mid, y, color=col, ls=ls, lw=1.2, marker=mk, ms=3, label=name)
    axB.set(xscale='log', xlabel='启动后时间 (min)', ylabel='永磁体 RMSE (°C)', ylim=(0, 16))
    axB.set_xticks([1, 3, 10, 30, 100]); axB.set_xticklabels(['1', '3', '10', '30', '100'])
    axB.legend(loc='upper right', handlelength=2.2)
    axA.grid(axis='y', color=GRID, lw=.5); axA.set_axisbelow(True)
    label(axA, 'a'); label(axB, 'b')
    write_csv('fig_forgetting_decay', ['pid', 'time_min', 'V', 'bound'], rows)
    write_csv('fig_forgetting_pm_rmse', ['bin_mid_min', 'known_init', 'cold_start', 'cold_start_stator_correction'],
              [[m, a, b, c] for m, a, b, c in zip(mid, s['pm_curve_a'], s['pm_curve_b'], s['kf']['stator']['pm_curve'])])
    save(fig, 'fig_forgetting')


# ---------------------------------------------------------------- figure: runaway threshold and safe envelope
def fig_safety():
    S = D['stability']
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(FULL, 2.15), gridspec_kw={'wspace': .28})
    b = S['bifurcation']
    I = np.array([r['i_a'] for r in b])
    curves = [('无铜阻反馈', 'T_linear', '#9A9A9A', '--'), ('数据辨识的反馈系数', 'T_feedback', '#0F4D92', '-'),
              ('手册铜阻温度系数', 'T_iec', '#B64342', '-')]
    axA.axvspan(0, S['max_current_in_data_a'], color='#F2F2F2', lw=0)
    axA.text(8, 282, '训练数据覆盖的电流', fontsize=6.5, color='#606060', va='top')
    for name, key, col, ls in curves:
        axA.plot(I, [r[key][3] for r in b], color=col, ls=ls, lw=1.2, label=name)
    ic = S['critical_current_iec_a']
    axA.axvline(ic, color='#B64342', lw=.7, ls=':')
    axA.text(ic - 6, 150, f'临界电流\n{ic:.0f} A', color='#B64342', fontsize=6.5, ha='right', va='center')
    axA.axhline(S['limits']['winding_c'], color=INK, lw=.5, ls=':')
    axA.text(6, S['limits']['winding_c'] + 4, '绕组限值 120 °C', fontsize=6.5, va='bottom')
    axA.set(xlim=(0, 560), ylim=(20, 300), xlabel='电流 (A)', ylabel='稳态绕组温度 (°C)')
    axA.legend(loc='upper left', bbox_to_anchor=(0, .9), handlelength=2.2)

    env = S['envelope']
    blues = {'25': '#A6C8E6', '45': '#3775BA', '65': '#0F3466'}
    rows = []
    for tc, col in blues.items():
        n = np.array([r['rpm'] for r in env[tc]]) / 1000; i = np.array([r['i_max_a'] for r in env[tc]])
        axB.plot(n, i, color=col, lw=1.3)
        axB.text(n[-1] + .08, i[-1], f'{tc} °C', color=INK, fontsize=6.5, va='center')
        rows += [[tc, a, bb] for a, bb in zip(n * 1000, i)]
    k = len(env['25']) // 2
    i25, i65 = env['25'][k]['i_max_a'], env['65'][k]['i_max_a']
    axB.annotate('', xy=(3, i65), xytext=(3, i25), arrowprops=dict(arrowstyle='->', lw=.7, color=INK))
    axB.text(3, i65 - 7, f'−{(1 - i65 / i25) * 100:.0f}%', fontsize=6.5, va='top', ha='center')
    axB.text(n[-1] + .08, env['25'][-1]['i_max_a'] + 16, '冷却液', fontsize=6.5, color='#606060', va='center')
    axB.set(xlim=(0, 6.6), ylim=(120, 300), xlabel='转速 (krpm)', ylabel='最大持续电流 (A)')
    label(axA, 'a'); label(axB, 'b')
    write_csv('fig_safety_steady', ['current_a', 'Tw_no_feedback', 'Tw_identified', 'Tw_handbook'],
              [[r['i_a'], r['T_linear'][3], r['T_feedback'][3], r['T_iec'][3]] for r in b])
    write_csv('fig_safety_envelope', ['coolant_c', 'rpm', 'i_max_a'], rows)
    save(fig, 'fig_safety')


if __name__ == '__main__':
    pid = fig_forecast(); fig_physics(); fig_forgetting(); fig_safety()
    print('figures written; forecast profile', pid)
