"""Publication figures at the actual two-column or one-column print size.
See display_plan.md and results/source. All rows are plotted without smoothing.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
DATA=R/'results/source'
F=R/'figures'
F.mkdir(exist_ok=True)
sys.path.insert(0,str(Path(os.getenv('CODEX_HOME',Path.home()/'.codex'))/'skills/nature-figure/scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

NAMES=['SP-NODE','LPTN','SINDy']
INK='#171C22'
GREY='#676D73'
C=['#095694','#BB541E','#437960']
SHAPES=['o','s','^']
DASH=['-',(0,(5,2.4)),(0,(1.5,1.65))]
WIDTH=[1.55,1.18,1.26]
plt.rcParams.update({
    'font.family':['Arial','Microsoft YaHei','DejaVu Sans'],'font.size':8.5,
    'font.weight':'normal','axes.labelcolor':INK,'text.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':INK,'axes.linewidth':.65,'axes.labelpad':3,
    'xtick.color':INK,'ytick.color':INK,'axes.unicode_minus':True,
    'xtick.major.size':2.7,'ytick.major.size':2.7,
    'xtick.major.width':.65,'ytick.major.width':.65,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelsize':8.5,
    'xtick.major.pad':2.5,'ytick.major.pad':2.5,
    'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'paper-sp-node',
    'pdf.compression':6,'lines.solid_capstyle':'round','lines.solid_joinstyle':'round'
})


def save(fig,name):
    fig.canvas.draw()
    if len(fig.axes)>1:
        require_matplotlib_panel_alignment(fig,json_out=F/(name+'.alignment.json'),
                                          tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    else:
        require_matplotlib_panel_alignment(fig,json_out=F/(name+'.alignment.json'))
    fig.savefig(F/(name+'.pdf'),metadata={'CreationDate':None,'Title':name,'Creator':'SP-NODE'})
    fig.savefig(F/(name+'.svg'),metadata={'Date':None})
    fig.savefig(F/(name+'.png'),dpi=600)
    fig.savefig(F/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def key(ax,point=False,where='upper right',outside=False):
    icons=[]
    for k in range(3):
        icons.append(Line2D([],[],label=NAMES[k],color=C[k],lw=WIDTH[k],
          ls='none' if point else DASH[k],marker=SHAPES[k],ms=4.6 if k==2 else 4.15,
          markeredgewidth=.8,markerfacecolor='white' if k else C[k]))
    args=dict(ncol=3,loc=where,fontsize=8.3,borderpad=0,frameon=False,handlelength=1 if point else 2,
              columnspacing=1.25,handletextpad=.38,borderaxespad=0)
    if outside: args['bbox_to_anchor']=(.5,1.09)
    return ax.legend(handles=icons,**args)


def label(ax,letter,title):
    ax.text(-.145,1.075,letter,weight='bold',fontsize=11,transform=ax.transAxes,ha='left',va='bottom')
    ax.text(0,1.075,title,fontsize=9.4,transform=ax.transAxes,ha='left',va='bottom')


def forecast():
    e=pd.read_csv(DATA/'fig3_error.csv')
    profiles=pd.read_csv(DATA/'fig3_records.csv')
    assert len(profiles)==49 and (e.pid==11).all()
    f,(a,b)=plt.subplots(1,2,figsize=(6.875,192/72))
    f.subplots_adjust(left=.077,right=.978,bottom=.176,top=.814,wspace=.28)
    label(a,'a','工况 11 的磁体温度误差')
    label(b,'b','全部 49 段工况的配对比较')
    t=e.seconds/60
    a.axhline(0,lw=.62,color='#8B9299')
    for k in [2,1,0]:
        a.plot(t,e[NAMES[k]],color=C[k],lw=[1.23,1.04,1.1][k],ls=DASH[k])
    a.set(xlim=(0,t.max()),ylim=(-5,3.35),xticks=np.arange(0,61,10),yticks=[-4,-2,0,2],
          xlabel='运行时间（min）',ylabel='磁体估计值 − 实测值（℃）')
    handles=[Line2D([],[],lw=WIDTH[k],ls=DASH[k],color=C[k],label=NAMES[k]) for k in range(3)]
    a.legend(handles=handles,ncol=3,loc='upper center',frameon=False,fontsize=8.1,handletextpad=.36,
             columnspacing=1.12,borderpad=.12,handlelength=1.9)
    # Lines connect the actual three values for one profile. The central column is the reference.
    order=[1,0,2]
    x=np.arange(3)
    vals=profiles[[NAMES[i] for i in order]].to_numpy()
    b.plot(x,vals.T,lw=.52,color='#B2B9BF',alpha=.78,zorder=1)
    for j,k in enumerate(order):
        y=vals[:,j]
        b.scatter(np.full(len(y),j),y,s=12 if k!=2 else 14,marker=SHAPES[k],
                  color=C[k],edgecolor='white',lw=.32,zorder=3)
        med=np.median(y)
        b.plot([j-.108,j+.108],[med]*2,lw=1.3,c=INK,zorder=5)
    b.set(ylim=(0,5.6),xlim=(-.38,2.38),xticks=x,xticklabels=[NAMES[i] for i in order],
          yticks=range(6),ylabel='磁体 RMSE（℃）')
    b.tick_params(axis='x',length=0,pad=5,labelsize=8.6)
    save(f,'fig_forecast')


def first_hour():
    q=pd.read_csv(DATA/'fig4_first_hour.csv')
    assert len(q)==12 and (q.records==46).all()
    f,ax=plt.subplots(figsize=(3.28125,148/72))
    f.subplots_adjust(left=.174,right=.982,top=.825,bottom=.218)
    for k in range(3):
        z=q[q.model==NAMES[k]].sort_values('begin_min')
        x=np.arange(4)+(k-1)*.21
        y=z.RMSE_C
        ax.errorbar(x,y,yerr=np.array([y-z.low_C,z.high_C-y]),capsize=2.35,capthick=.82,
                    color=C[k],marker=SHAPES[k],ls='none',mew=1,ms=4.6 if k!=2 else 5,
                    elinewidth=1.1 if k==0 else .94,mfc='white' if k else C[k])
    ax.set(ylim=(0,7.05),xlim=(-.54,3.54),yticks=[0,2,4,6],xticks=range(4),
           xticklabels=['0–5','5–15','15–30','30–60'],ylabel='磁体 RMSE（℃）',xlabel='首启后的时间段（min）')
    key(ax,point=True,where='lower center',outside=True)
    save(f,'first_hour')


def history():
    q=pd.read_csv(DATA/'fig5_history.csv')
    assert len(q)==180 and (q.records==49).all()
    f,(a,b)=plt.subplots(1,2,figsize=(6.875,175/72))
    f.subplots_adjust(left=.077,right=.973,bottom=.19,top=.79,wspace=.285)
    label(a,'a','保留历史')
    label(b,'b','无历史重启')
    for ax,scene,ymax,ticks in [(a,'matched',3.05,[0,1,2,3]),(b,'reset',9.1,[0,2,4,6,8])]:
        for k in [1,2,0]:
            line=q[(q.condition==scene)&(q.model==NAMES[k])].sort_values('end_min')
            x=line.end_min.to_numpy()
            y=line.RMSE_C.to_numpy()
            ax.plot(x,y,ls=DASH[k],c=C[k],lw=WIDTH[k],zorder=2)
            # Stagger the symbols along exact observations so the two baselines remain legible.
            keep=([0,4,9,14,19,24,29],[2,7,12,17,22,27],[1,5,10,15,20,25,29])[k]
            ax.scatter(x[keep],y[keep],s=17 if k!=2 else 21,marker=SHAPES[k],
              facecolor='white' if k else C[k],edgecolor=C[k] if k else 'white',
              linewidth=.95 if k else .48,zorder=3)
        ax.set(xlim=(.25,30.85),ylim=(0,ymax),xticks=[1,5,10,15,20,25,30],yticks=ticks,
               xlabel='切点后时间（min）',ylabel='逐分钟磁体 RMSE（℃）')
    handles=[Line2D([],[],label=NAMES[k],color=C[k],lw=WIDTH[k],ls=DASH[k],marker=SHAPES[k],
              ms=4.3,markerfacecolor='white' if k else C[k]) for k in range(3)]
    f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.01),ncol=3,
            handletextpad=.48,columnspacing=1.75,frameon=False,fontsize=8.6)
    save(f,'history')


if __name__=='__main__':
    from architecture import draw
    draw(F)
    forecast()
    first_hour()
    history()

