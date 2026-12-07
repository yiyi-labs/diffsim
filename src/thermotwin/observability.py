"""Finite sampled observability of a frozen, learned thermal ODE.

This is an ideal-model experiment about the INITIAL state, not a forecast
confidence interval. Independent Gaussian measurement noise and P0 are assumed.
No measured temperatures or future inputs enter this diagnostic.
"""
from itertools import combinations
import numpy as np
from scipy.linalg import expm


def sampled_information(A, sensors, horizon_s=600., interval_s=10.,
                        prior_std_c=5., noise_std_c=1.):
    A = np.asarray(A, dtype=np.float64)
    if A.shape != (4, 4) or not np.isfinite(A).all():
        raise ValueError('A must be a finite 4 by 4 matrix')
    params = [horizon_s, interval_s, prior_std_c, noise_std_c]
    if not np.isfinite(params).all() or min(params) <= 0 or horizon_s < interval_s:
        raise ValueError('invalid observation assumptions')
    sensors = sorted(set(sensors))
    if any(s not in [1, 2, 3] for s in sensors):
        raise ValueError('only stator sensors are allowed; PM stays hidden')
    times = np.arange(int(np.floor(horizon_s / interval_s)) + 1) * interval_s
    transitions = np.stack([expm(A * t) for t in times])
    info = np.zeros((4, 4)); prior_precision = np.eye(4) / prior_std_c**2
    std = [float(prior_std_c)]
    for F in transitions[1:]:  # first observation is at 10 s, never at t0
        J = F[sensors, :]
        info += J.T @ J / noise_std_c**2
        covariance = np.linalg.solve(prior_precision + info, np.eye(4))
        std.append(float(np.sqrt(max(0., covariance[0, 0]))))
    eigenvalues = np.linalg.eigvalsh(info)
    cutoff = max(1e-12, float(eigenvalues[-1]) * 1e-10)
    return {
        'sensors': sensors, 'time_s': times.tolist(),
        'pm_initial_std_c': std, 'final_pm_initial_std_c': std[-1],
        'information_matrix': info.tolist(), 'information_eigenvalues': eigenvalues.tolist(),
        'numerical_rank': int(np.count_nonzero(eigenvalues > cutoff)), 'rank_cutoff': cutoff,
        'pm_perturbation_response_c': (transitions[:, :, 0] * prior_std_c).tolist(),
        'prior_std_c': prior_std_c, 'noise_std_c': noise_std_c,
        'interval_s': interval_s, 'horizon_s': float(times[-1]),
    }


def sensor_study(A, sensors, horizon_s=600.):
    chosen = sampled_information(A, sensors, horizon_s)
    ranking = []
    for count in [1, 2, 3]:
        for subset in combinations([1, 2, 3], count):
            result = sampled_information(A, subset, horizon_s)
            ranking.append({key: result[key] for key in
                            ['sensors', 'final_pm_initial_std_c', 'numerical_rank']})
    chosen['alternatives'] = sorted(ranking, key=lambda row:
                                   (len(row['sensors']), row['final_pm_initial_std_c']))
    chosen['assumptions'] = {
        'operating_point': 'current inputs frozen for the whole window',
        'initial_state': 'independent Gaussian prior, 5 C standard deviation on all four nodes',
        'measurement': 'selected stator nodes every 10 s, independent 1 C Gaussian noise',
        'model': 'known exact coefficients, no process noise or model error',
        'interpretation': 'posterior uncertainty of the initial PM temperature; not calibrated real-world confidence',
    }
    return chosen
