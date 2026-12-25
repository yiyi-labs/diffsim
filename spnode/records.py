"""Calibration on training profiles only. Temperatures are in degrees Celsius."""
import numpy as np


from th.model import DATA, record



def profile(pid):
    p = record(pid)
    with np.load(DATA / "processed" / f"profile_{pid}.npz") as f:
        p["boundary"] = f["u"][::10, :2].astype(float)
    return p


def restarts(p):
    last = len(p["u"]) - 360
    if last < 10:
        return []
    return np.linspace(min(360, last // 2), last, 5, dtype=int).tolist()



def streams(p):
    for j,k in enumerate([0]+restarts(p)):
        stop=k+360 if j else None
        yield j,k,p['u'][k:stop],p['y'][k:k+361 if j else None]
