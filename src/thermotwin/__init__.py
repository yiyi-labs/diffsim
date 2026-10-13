"""ThermoTwin: physical operators are shared by training and the local API."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
INPUTS = ['ambient','coolant','u_d','u_q','motor_speed','i_d','i_q']
STATES = ['pm','stator_yoke','stator_tooth','stator_winding']
DT = 0.5
