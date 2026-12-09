"""Numerical contracts of the shared solver and the three model families (synthetic inputs)."""
import numpy as np
import torch
from scipy.linalg import expm
from core.data import FEATURES, features
from core.ode import zoh, scan, pack, simulate, contraction_rates
from core.lptn import PhysicsLPTN, ALPHA_CU
from core.sindy import SINDy, terms, theta
from core.node import NeuralODE
from core import export as X


def synthetic_raw(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.column_stack([np.full(n, 25.), 40 + 5 * np.sin(t / 50), rng.normal(0, 60, n), rng.normal(60, 30, n),
                            2000 + 1500 * np.sin(t / 80), -np.abs(rng.normal(50, 30, n)), rng.normal(80, 60, n)])


def profile(n=80, seed=0):
    u = features(synthetic_raw(n, seed))
    return {'pid': seed, 'u': u, 'y': np.tile([30., 35., 38., 45.], (n + 1, 1))}


def test_feature_pool_is_ten_named_columns():
    assert features(synthetic_raw(10)).shape == (10, len(FEATURES)) == (10, 10)


def test_zoh_matches_variation_of_constants():
    m = PhysicsLPTN()
    with torch.no_grad():
        A, b, _ = m.system(torch.tensor(profile(3)['u']))
        Phi, q = zoh(A, b, 5.0)
    for k in range(3):
        a, bb = A[k].numpy(), b[k].numpy()
        assert np.allclose(Phi[k].numpy(), expm(5 * a), atol=1e-12)
        assert np.allclose(q[k].numpy(), np.linalg.solve(a, (expm(5 * a) - np.eye(4)) @ bb), atol=1e-9)


def test_prefix_scan_equals_sequential_recursion():
    m = PhysicsLPTN(); batch = pack([profile(50, 0), profile(37, 1)])
    pred = simulate(m, batch)
    A, b, _ = m.system(batch['u'][:1, :50])
    Phi, q = zoh(A[0], b[0])
    x = batch['y'][0, 0]; seq = [x]
    for k in range(50):
        x = Phi[k] @ x + q[k]; seq.append(x)
    assert torch.allclose(pred[0], torch.stack(seq), atol=1e-9)
    assert torch.allclose(pred[1, 38:], pred[1, 37].expand(13, 4))      # padding steps hold the state


def test_lptn_is_contractive_without_feedback():
    m = PhysicsLPTN(); batch = pack([profile()])
    with torch.no_grad():
        A, _, C = m.system(batch['u'], alpha=0.0)
        r = torch.sqrt(C); S = r[:, None] * A / r[None, :]
        assert torch.allclose(S, S.transpose(-1, -2), atol=1e-12)
        assert torch.linalg.eigvalsh(S).max() < 0


def test_critical_current_is_where_the_eigenvalue_crosses_zero():
    m = PhysicsLPTN(); proxy = {'V2': [0, 0, 0], 'idn': [0, 0]}
    Ic = X.critical_current(m, 3000., alpha=ALPHA_CU)
    lam = lambda I: X.steady_state(m, X.operating_point(25, 25, I, 3000., proxy), alpha=ALPHA_CU)[1]
    assert lam(0.99 * Ic) < 0 < lam(1.01 * Ic)


def test_sindy_terms_rebuild_the_regression_right_hand_side():
    p = profile(20); T = p['y'][:-1] + np.random.default_rng(1).normal(0, 2, (20, 4))
    rng = np.random.default_rng(2)
    coef = [np.where(rng.random(len(terms(i))) < .5, rng.uniform(0, 1e-3, len(terms(i))), 0) for i in range(4)]
    A, b, _ = SINDy(coef).system(torch.tensor(p['u']))
    rhs = (A.numpy() @ T[..., None])[..., 0] + b.numpy()
    for i in range(4):
        assert np.allclose(rhs[:, i], theta(p['u'], T, i) @ coef[i], atol=1e-10)


def test_neural_ode_is_stable_for_any_weights():
    torch.manual_seed(0); u = profile()['u']
    m = NeuralODE(u.mean(0), u.std(0) + 1e-9)
    for prm in m.parameters(): prm.data.normal_(0, 3)
    assert contraction_rates(m, pack([profile()]))[0] < 0
