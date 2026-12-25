"""Original five-second profile and window metrics. Rates are fractions."""
from .dataset import *
def windows(e,hot):
    # [arm, time, 4]
    n=e.shape[1]
    pm=e[:,:,0]
    good=np.abs(pm)<=2
    g=np.cumsum(np.pad(good,((0,0),(1,0))),axis=1)
    streak=(g[:,12:]-g[:,:-12])==12
    stats=dict(n=n,n5=60,n30=360,late_n=max(n-720,0),hot=int(hot.sum()),
               entry=np.where(good.any(1),5*(good.argmax(1)+1),np.inf),
               confirm=np.where(streak.any(1),5*(streak.argmax(1)+12),np.inf),
               fail=(~streak.any(1)).astype(int),pm5=rms(pm[:,:60],1),pm30=rms(pm[:,:360],1),
               late=rms(pm[:,720:],1) if n>720 else np.nan,pm=rms(pm,1),four=rms(e,(1,2)),
               yoke=rms(e[:,:,1],1),tooth=rms(e[:,:,2],1),winding=rms(e[:,:,3],1),
               bias=pm.mean(1),mae=abs(pm).mean(1),under=np.maximum(0,-pm.min(1)),over=np.maximum(0,pm.max(1)))
    stats['p95'],stats['p99']=np.quantile(abs(pm),[.95,.99],axis=1)
    high=pm[:,hot]
    hit=high < -5
    stats.update(severe=hit.sum(1),over5=(high>5).sum(1),mag_sum=-(high*hit).sum(1),
                 longest=[max((b-a for a,b in spans(x)),default=0)*5 for x in (pm < -5)&hot])
    if hot.any():
        stats.update(hot_bias=high.mean(1),hot_under=np.maximum(-high.min(1),0),hot_over=np.maximum(high.max(1),0))
        stats['over95'],stats['over99']=np.quantile(high.clip(min=0),[.95,.99],axis=1)
    else:stats.update(hot_bias=np.nan,hot_under=np.nan,hot_over=np.nan,over95=np.nan,over99=np.nan)
    return [{k:(v[a] if np.ndim(v) else v) for k,v in stats.items()} for a in range(len(e))]

def pool(df,err,high,profiles=False):
    # Error vector contains only PM. Never join streaks across windows.
    vals={k:df[k].to_numpy() for k in df}
    dot=lambda k,w:np.nansum(vals[k]*vals[w])
    row={k:vals[k].sum() for k in ['n','n5','n30','late_n','hot','severe','over5','mag_sum']}
    for k in ['pm5','pm30','pm','late','four','yoke','tooth','winding']:
        w={'pm5':'n5','pm30':'n30','late':'late_n'}.get(k,'n')
        row[k]=np.sqrt(ratio(np.nansum(vals[k]**2*vals[w]),row[w]))
    for k in ['bias','mae']:row[k]=dot(k,'n')/row['n']
    for k in ['under','over','longest','hot_under','hot_over']:
        row[k]=np.nanmax(vals[k]) if np.isfinite(vals[k]).any() else np.nan
    row.update(episodes=len(df),fail=vals['fail'].mean(),entry=med(vals['entry']),confirm=med(vals['confirm']),
               rate=ratio(row['severe'],row['hot']),hot_bias=ratio(dot('hot_bias','hot'),row['hot']),
               hit_amplitude=ratio(row['mag_sum'],row['severe']),over_rate=ratio(row['over5'],row['hot']))
    row['p95'],row['p99']=np.quantile(abs(err),[.95,.99])
    row['over95'],row['over99']=np.quantile(high.clip(min=0),[.95,.99]) if len(high) else (np.nan,np.nan)
    if profiles is not False:
        row['records']=len(profiles)
        for k in ['pm','four','pm5','pm30','late']:
            val=profiles[k].dropna().sort_values(ascending=False)
            row.update({k+'_macro':val.mean(),k+'_worst20':val.iloc[:math.ceil(.2*len(val))].mean(),k+'_worst':val.max()})
    return row
