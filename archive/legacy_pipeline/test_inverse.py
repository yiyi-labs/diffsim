"""Numerical contracts of the data-to-ODE inverse pipeline (synthetic inputs)."""
import numpy as np
import torch
from scipy.linalg import expm
from thermotwin import inverse as I


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    u = np.column_stack([np.full(n, 25.), 40 + 5 * np.sin(np.arange(n) / 30), rng.uniform(0, 4, n),
                         rng.uniform(0, 5, n), np.zeros(n), rng.uniform(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    u[:, 4] = u[:, 3] ** 2
    return {'u': u, 'y': np.tile([30., 35., 38., 45.], (n + 1, 1))}


def test_scan_equals_sequential_recursion():
    prof = synthetic()
    th = torch.tensor(I.THETA0)
    A, b, _ = I.system(th, torch.tensor(prof['u']))
    Phi, q = I.transitions(A, b)
    x = torch.tensor(prof['y'][0]); seq = [x]
    for k in range(len(Phi)):
        x = Phi[k] @ x + q[k]; seq.append(x)
    assert torch.allclose(I.scan(Phi, q, torch.tensor(prof['y'][0])), torch.stack(seq), atol=1e-10)


def test_zoh_transition_matches_variation_of_constants():
    prof = synthetic(5)
    A, b, _ = I.system(torch.tensor(I.THETA0), torch.tensor(prof['u']))
    Phi, q = I.transitions(A, b)
    a, bb = A[2].numpy(), b[2].numpy()
    E = expm(I.H * a)
    assert np.allclose(Phi[2].numpy(), E, atol=1e-12)
    assert np.allclose(q[2].numpy(), np.linalg.solve(a, (E - np.eye(4)) @ bb), atol=1e-9)


def test_conductance_matrix_is_reciprocal_and_dissipative():
    u = torch.tensor(synthetic(50)['u'])
    A, _, C = I.system(torch.tensor(I.THETA0), u, I.SPECS['M0'])
    s = torch.sqrt(C)
    S = s[:, None] * A / s[None, :]
    assert torch.allclose(S, S.transpose(1, 2), atol=1e-14)
    assert torch.linalg.eigvalsh(S).max() < 0


def test_critical_current_matches_matrix_determinant_lemma():
    th = I.THETA0
    rpm = 3000.
    Ic = I.critical_current(th, rpm)
    u = torch.tensor([[25., 25., 0., rpm / 1e3, (rpm / 1e3) ** 2, 0., 0., 0.]], dtype=torch.float64)
    A0, _, C = I.system(torch.tensor(th), u, I.SPECS['M0'])
    K = -(C[:, None] * A0[0]).numpy()                    # L + G_b
    a_cu = np.exp(th[I.P['a_cu']])
    closed = np.sqrt(1 / (I.ALPHA_CU * a_cu * np.linalg.inv(K)[3, 3]) * 1e4)
    assert abs(Ic - closed) / closed < 1e-6


def test_sherman_morrison_amplification_of_winding_steady_state():
    th = I.THETA0; Ic = I.critical_current(th, 3000.)
    for frac in [.3, .6, .9]:
        T1, _ = I.steady_state(th, 25., 25., frac * Ic, 3000.)
        # linear reference uses the same source vector (1-20 alpha) a_cu I^2 and no feedback
        u = torch.tensor([[25., 25., (frac * Ic) ** 2 / 1e4, 3., 9., 0., 0., 0.]], dtype=torch.float64)
        A, b, _ = I.system(torch.tensor(th), u)
        A = A.clone(); A[0, 3, 3] -= I.ALPHA_CU * np.exp(th[I.P['a_cu']]) * (frac * Ic) ** 2 / 1e4
        Tlin = np.linalg.solve(A[0].numpy(), -b[0].numpy())
        assert abs(T1[3] - Tlin[3] / (1 - frac ** 2)) < 1e-6 * abs(T1[3])


def test_constrained_stlsq_respects_signs_and_recovers_sparse_truth():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 6)); truth = np.array([0.8, 0, 0, 0.3, 0, -0.5])
    y = X @ truth + 0.01 * rng.normal(size=2000)
    lo = np.array([0, 0, 0, 0, 0, -np.inf]); hi = np.full(6, np.inf)
    xi = I.stlsq(X, y, 0.05, bounds=(lo, hi))
    assert np.all(xi[:5] >= 0)
    assert np.allclose(xi, truth, atol=0.02)
    assert (xi != 0).sum() == 3


def test_finite_difference_jacobian_matches_forward_ad():
    assert I.verify_jacobian(I.THETA0, synthetic(80)) < 1e-6


def test_ljung_box_accepts_white_noise_and_rejects_random_walk():
    rng = np.random.default_rng(2)
    assert I.ljung_box(rng.normal(size=3000))[1] > 0.01
    assert I.ljung_box(np.cumsum(rng.normal(size=3000)))[1] < 1e-6
