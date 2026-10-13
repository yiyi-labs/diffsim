import numpy as np
from scipy.linalg import expm
from thermotwin.startup import motor_startup, PARAMETERS


def test_linear_motor_against_closed_form():
    d=motor_startup(ramp_s=0,feedback=False);p=d['parameters']
    A=np.array([[-p['R0']/p['L'],-p['K']/p['L']],[p['K']/p['J'],-p['b']/p['J']]])
    equilibrium=np.linalg.solve(-A,[24/p['L'],0])
    for k in [1,10,50,100,500,1500]:
        exact=equilibrium-expm(A*d['time'][k])@equilibrium
        actual=[d['current_a'][k],d['rpm'][k]*2*np.pi/60]
        np.testing.assert_allclose(actual,exact,rtol=2e-8,atol=1e-8)


def test_nonlinear_independent_reference_energy_and_start():
    d=motor_startup();reference=motor_startup(method='DOP853')
    for key in ['rpm','current_a','temperature_c','angle_rad']:
        np.testing.assert_allclose(d[key],reference[key],rtol=2e-7,atol=1e-6)
    assert d['rpm'][0]==0 and d['current_a'][0]==0 and d['temperature_c'][0]==20
    assert d['rpm'][50]>d['rpm'][1] and d['rpm'][500]>d['rpm'][50]
    assert d['energy_balance_error_j']<1e-4
    np.testing.assert_allclose(np.gradient(d['angle_rad'],.02)[5:-5],np.array(d['rpm'])[5:-5]*2*np.pi/60,rtol=.002,atol=.02)


def test_zero_drive_load_inertia_and_softstart():
    zero=motor_startup(voltage=0)
    np.testing.assert_array_equal(zero['rpm'],np.zeros(1501))
    np.testing.assert_array_equal(zero['temperature_c'],np.full(1501,20.))
    base=motor_startup();heavy=motor_startup(load=.02);slow=motor_startup(inertia=.1)
    assert heavy['rpm'][-1]<base['rpm'][-1] and slow['rpm'][100]<base['rpm'][100]
    hard=motor_startup(ramp_s=0)
    assert max(base['current_a'])<max(hard['current_a'])
