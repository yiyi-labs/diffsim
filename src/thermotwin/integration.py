"""Inspectable one-step calculation, using the deployed model's frozen A and b.

Compute integration in float64 *after* evaluating the deployed coefficients.
This isolates integration error from coefficient precision and model error.
"""
import numpy as np
import torch
from scipy.linalg import expm
from scipy.integrate import solve_ivp


def affine_calculation(A, b, initial, h):
    A, b, initial = (np.asarray(x, dtype=np.float64) for x in (A, b, initial))
    n = len(initial)
    augmented = np.zeros((n + 1, n + 1))
    augmented[:n, :n], augmented[:n, n] = A, b
    transition = expm(h * augmented)
    F, q = transition[:n, :n], transition[:n, n]
    rhs = lambda x: A @ x + b
    k1 = rhs(initial)
    k2 = rhs(initial + h * k1 / 2)
    k3 = rhs(initial + h * k2 / 2)
    k4 = rhs(initial + h * k3)
    exact = F @ initial + q
    euler = initial + h * k1
    rk4 = initial + h * (k1 + 2*k2 + 2*k3 + k4) / 6
    ref = solve_ivp(lambda t, x: rhs(x), [0, h], initial, method='DOP853',
                    rtol=2e-12, atol=2e-13)
    if not ref.success:
        raise RuntimeError(ref.message)
    reference = ref.y[:, -1]
    return {'A': A.tolist(), 'b': b.tolist(), 'initial_c': initial.tolist(),
            'rhs_c_per_s': k1.tolist(), 'F': F.tolist(), 'q': q.tolist(),
            'row_products': (F * initial[None, :]).tolist(),
            'next_c': exact.tolist(), 'euler_c': euler.tolist(), 'rk4_c': rk4.tolist(),
            'rk_slopes': np.array([k1, k2, k3, k4]).tolist(),
            'reference_c': reference.tolist(), 'h_s': h,
            'errors_c': {name: np.abs(value-reference).tolist()
                         for name, value in [('exponential', exact), ('euler', euler), ('rk4', rk4)]},
            'max_reference_error_c': float(np.max(np.abs(exact-reference))),
            'precision': 'float64 integration, deployed coefficient precision',
            'assumption': 'current input frozen throughout this step; not future measured input'}


def model_calculation(model, u, initial, h):
    with torch.no_grad():
        dtype = next(model.parameters()).dtype
        A, b = model.matrices(torch.as_tensor(u, dtype=dtype))
    return affine_calculation(A.numpy(), b.numpy(), initial, h)
