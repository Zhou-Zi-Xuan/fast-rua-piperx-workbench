"""Installed single-arm PiperX hardware and calibration used by the real adapter."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
CALIBRATION = ROOT / 'data/calibration/global/20261204_175220'
GRIPPER_STROKE_M = 0.080
MAX_TCP_SPEED_M_S = 0.020
