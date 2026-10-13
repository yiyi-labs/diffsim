"""Independent solver, energy, limiting case and RK4 convergence evidence."""
import sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
import numpy as np
from scipy.linalg import expm
from thermotwin.startup import motor_startup,startup_rhs

d=motor_startup();ref=motor_startup(method='DOP853');linear=motor_startup(ramp_s=0,feedback=False)
p=linear['parameters'];A=np.array([[-p['R0']/p['L'],-p['K']/p['L']],[p['K']/p['J'],-p['b']/p['J']]])
eq=np.linalg.solve(-A,[24/p['L'],0]);exact=np.array([eq-expm(A*t)@eq for t in linear['time']])
actual=np.column_stack([linear['current_a'],np.array(linear['rpm'])*2*np.pi/60])
rhs,_,_=startup_rhs(ramp_s=0);reference=np.array([motor_startup(ramp_s=0)[key][-1] for key in ['current_a','rpm','temperature_c']]);reference[1]*=2*np.pi/60
errors=[]
for h in [.02,.01,.005]:
    y=np.array([0.,0.,20.,0.,0.])
    for k in range(round(30/h)):
        t=k*h;a=rhs(t,y);b=rhs(t+h/2,y+h*a/2);c=rhs(t+h/2,y+h*b/2);e=rhs(t+h,y+h*c);y+=h*(a+2*b+2*c+e)/6
    # Final thermal error retains integration error after fast modes have decayed.
    errors.append({'dt_s':h,'final_temperature_error_c':abs(float(y[2]-reference[2]))})
report={'source_kind':'SYNTHETIC','linear_closed_form_max_error_i_omega':np.max(np.abs(exact-actual),axis=0).tolist(),
        'radau_dop853_max_error':{k:float(np.max(np.abs(np.array(d[k])-ref[k]))) for k in ['rpm','current_a','temperature_c','angle_rad']},
        'energy_balance_error_j':d['energy_balance_error_j'],'rk4_convergence':errors,
        'initial_rpm':d['rpm'][0],'rpm_at_1s':d['rpm'][50],'rpm_at_10s':d['rpm'][500],'rpm_at_30s':d['rpm'][-1]}
assert report['energy_balance_error_j']<1e-4
assert errors[-1]['final_temperature_error_c']<errors[0]['final_temperature_error_c']
(root/'artifacts/startup_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
