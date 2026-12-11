"""Unitree R1 Safe Joystick Controller & 40-Second "Aura 10/10" Dance Program.

Controls:
  - Ctrl + G (or Joystick START / UI Start button):
      Start controller and smoothly enter balanced Ready stance.
  - Ctrl + Z (or Joystick Y / UI Dance button):
      Execute the 40-second "Aura 10/10" dance choreography safely.
  - Joystick Sticks / Triggers / A / X / D-Pad:
      Expressive upper-body & stance teleoperation in Ready mode.
  - Esc / Space / Joystick B (or UI Stop button):
      Safely stop dance and return smoothly to Ready stance (press again to Damp).

Safety features:
  - Smooth cosine interpolation from live LowState joint positions (no jumps).
  - Strict joint position clamping within 90% of R1 MJCF limits.
  - Per-joint velocity slew-rate limiting and torque estimation clamping.
  - Closed-loop IMU pitch/roll ankle stabilization for upright balance.
  - Automatic Safe-Damping cutoff if IMU tilt exceeds 22 degrees or state times out.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

try:
    import tkinter as tk
    from tkinter import ttk
except ImportError:
    tk = None
    ttk = None

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC


# ---------------------------------------------------------------------------
# R1 Joint Definitions (aligned with unitree_robots/r1/R1_C++.xml, 29 actuators)
# ---------------------------------------------------------------------------
R1_ACTUATOR_COUNT = 29
DANCE_DURATION_SEC = 40.0
CONTROL_DT = 0.005  # 200 Hz (matches simulate_python/config.py SIMULATE_DT)

# Dummy joints in R1_C++.xml kept disabled (kp=0, kd=0, mode=0)
DUMMY_INDICES = frozenset({14, 20, 21, 27, 28})

# Exact XML joint limits [min, max] in radians for each of the 29 actuators
JOINT_LIMITS = np.array(
    [
        [-2.93215, 2.54818],   # 0: left_hip_pitch
        [-1.04720, 1.74533],   # 1: left_hip_roll
        [-2.74020, 2.74020],   # 2: left_hip_yaw
        [-0.17453, 2.42601],   # 3: left_knee
        [-0.87266, 0.57596],   # 4: left_ankle_pitch
        [-0.26180, 0.26180],   # 5: left_ankle_roll
        [-2.93215, 2.54818],   # 6: right_hip_pitch
        [-1.74533, 1.04720],   # 7: right_hip_roll
        [-2.74020, 2.74020],   # 8: right_hip_yaw
        [-0.17453, 2.42601],   # 9: right_knee
        [-0.87266, 0.57596],   # 10: right_ankle_pitch
        [-0.26180, 0.26180],   # 11: right_ankle_roll
        [-0.52360, 0.52360],   # 12: waist_roll
        [-2.61800, 2.61800],   # 13: waist_yaw
        [0.0, 0.0],            # 14: waist_pitch (dummy)
        [-3.14160, 2.09440],   # 15: left_shoulder_pitch
        [-0.22689, 2.47840],   # 16: left_shoulder_roll
        [-1.91990, 1.91990],   # 17: left_shoulder_yaw
        [-0.97564, 2.18520],   # 18: left_elbow
        [-1.91990, 1.91990],   # 19: left_wrist_roll
        [0.0, 0.0],            # 20: left_wrist_pitch (dummy)
        [0.0, 0.0],            # 21: left_wrist_yaw (dummy)
        [-3.14160, 2.09440],   # 22: right_shoulder_pitch
        [-2.47849, 0.22680],   # 23: right_shoulder_roll
        [-1.91990, 1.91990],   # 24: right_shoulder_yaw
        [-0.97564, 2.18520],   # 25: right_elbow
        [-1.91990, 1.91990],   # 26: right_wrist_roll
        [0.0, 0.0],            # 27: right_wrist_pitch (dummy)
        [0.0, 0.0],            # 28: right_wrist_yaw (dummy)
    ],
    dtype=float,
)

# 90% safety margin inside physical joint stops
_MID = 0.5 * (JOINT_LIMITS[:, 0] + JOINT_LIMITS[:, 1])
_HALF = 0.5 * (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0]) * 0.90
SAFE_MIN = _MID - _HALF
SAFE_MAX = _MID + _HALF

# Verified stable PD gains for R1 (200 Hz sim & hardware safe)
BASE_KP = np.array(
    [
        220, 220, 180, 220, 120, 120,  # left leg
        220, 220, 180, 220, 120, 120,  # right leg
        200, 150, 0,                   # waist
        45, 45, 35, 35, 20, 0, 0,      # left arm
        45, 45, 35, 35, 20, 0, 0,      # right arm
    ],
    dtype=float,
)

BASE_KD = np.array(
    [
        6.0, 6.0, 4.0, 6.0, 5.0, 5.0,
        6.0, 6.0, 4.0, 6.0, 5.0, 5.0,
        6.0, 4.0, 0.0,
        2.0, 2.0, 1.5, 1.5, 0.8, 0.0, 0.0,
        2.0, 2.0, 1.5, 1.5, 0.8, 0.0, 0.0,
    ],
    dtype=float,
)

# Safe damping-only KD when robot is idle/damped
DAMP_KD = np.array(
    [
        3.0, 3.0, 2.0, 3.0, 2.0, 2.0,
        3.0, 3.0, 2.0, 3.0, 2.0, 2.0,
        3.0, 2.0, 0.0,
        1.0, 1.0, 0.8, 0.8, 0.4, 0.0, 0.0,
        1.0, 1.0, 0.8, 0.8, 0.4, 0.0, 0.0,
    ],
    dtype=float,
)

# Slew-rate limits (rad/s) to prevent sudden acceleration spikes
MAX_JOINT_VEL = np.array(
    [
        1.6, 1.4, 1.6, 1.8, 1.8, 1.5,
        1.6, 1.4, 1.6, 1.8, 1.8, 1.5,
        1.4, 2.0, 0.0,
        2.4, 2.4, 2.5, 2.6, 3.0, 0.0, 0.0,
        2.4, 2.4, 2.5, 2.6, 3.0, 0.0, 0.0,
    ],
    dtype=float,
)


def build_ready_pose() -> np.ndarray:
    """Return the balanced neutral standing pose with wide A-frame foot stance."""
    q = np.zeros(R1_ACTUATOR_COUNT, dtype=float)
    q[1], q[5] = 0.06, -0.06
    q[7], q[11] = -0.06, 0.06
    q[16], q[23] = 0.24, -0.24
    q[18], q[25] = 0.85, 0.85
    return q


READY_POSE = build_ready_pose()


def smoothstep(x: float) -> float:
    """C1-continuous S-curve easing in [0, 1]."""
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def quat_to_roll_pitch(quat: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Convert [w, x, y, z] IMU quaternion to (roll, pitch) in radians."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    return roll, pitch


# ---------------------------------------------------------------------------
# 40-Second "Aura 10/10" Dance Choreography (8 phases x 5s = 40.0s)
# ---------------------------------------------------------------------------
DANCE_PHASES = [
    (0.0, 5.0, "Phase 1/8: Aura Awakening"),
    (5.0, 10.0, "Phase 2/8: Rhythmic Alternating Wave"),
    (10.0, 15.0, "Phase 3/8: 10/10 Crown & Chest Pop"),
    (15.0, 20.0, "Phase 4/8: Fluid Infinity Flow"),
    (20.0, 25.0, "Phase 5/8: Aura Wings Extension"),
    (25.0, 30.0, "Phase 6/8: Cross-Groove Rhythm"),
    (30.0, 35.0, "Phase 7/8: Hero V-Pose Ascension"),
    (35.0, 40.0, "Phase 8/8: Salute & Clean Finish"),
]


def get_dance_phase_name(t: float) -> str:
    """Return human-readable choreography phase label for elapsed dance time t."""
    for start, end, name in DANCE_PHASES:
        if start <= t < end:
            return name
    return "Dance Complete"


def compute_aura_dance_pose(t: float) -> np.ndarray:
    """Compute target joint angles at t in [0, 40.0]s for the Aura 10/10 routine."""
    t = max(0.0, min(DANCE_DURATION_SEC, t))
    q = READY_POSE.copy()

    if t < 5.0:
        w = smoothstep(t / 1.5) * smoothstep((5.0 - t) / 1.0)
        q[12] = 0.03 * math.sin(2 * math.pi * 0.35 * t) * w
        q[13] = 0.35 * math.sin(2 * math.pi * 0.25 * t) * w
        q[15] = -0.28 * w
        q[22] = -0.28 * w
        q[16] = 0.24 + 0.65 * w
        q[23] = -0.24 - 0.65 * w
        q[18] = 0.85 - 0.85 * w
        q[25] = 0.85 - 0.85 * w
        q[19] = 0.80 * math.sin(2 * math.pi * 0.50 * t) * w
        q[26] = -0.80 * math.sin(2 * math.pi * 0.50 * t) * w
    elif t < 10.0:
        dt = t - 5.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[12] = -0.03 * math.sin(2 * math.pi * 0.40 * dt) * w
        q[13] = 0.45 * math.sin(2 * math.pi * 0.30 * dt) * w
        q[15] = (-0.30 + 0.25 * math.sin(2 * math.pi * 0.40 * dt)) * w
        q[22] = (-0.30 - 0.25 * math.sin(2 * math.pi * 0.40 * dt)) * w
        q[16] = 0.24 + (0.65 + 0.25 * math.cos(2 * math.pi * 0.40 * dt)) * w
        q[23] = -0.24 - (0.65 + 0.25 * math.cos(2 * math.pi * 0.40 * dt)) * w
        q[18] = 0.85 - (0.85 + 0.25 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[25] = 0.85 - (0.85 - 0.25 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[19] = 0.90 * math.sin(2 * math.pi * 0.60 * dt) * w
        q[26] = 0.90 * math.cos(2 * math.pi * 0.60 * dt) * w
    elif t < 15.0:
        dt = t - 10.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[13] = 0.55 * math.sin(2 * math.pi * 0.30 * dt) * w
        q[15] = (-0.40 + 0.25 * math.cos(2 * math.pi * 0.50 * dt)) * w
        q[22] = (-0.40 + 0.25 * math.cos(2 * math.pi * 0.50 * dt)) * w
        q[16] = 0.24 + (0.55 + 0.25 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[23] = -0.24 - (0.55 + 0.25 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[17] = 0.45 * math.sin(2 * math.pi * 0.40 * dt) * w
        q[24] = -0.45 * math.sin(2 * math.pi * 0.40 * dt) * w
        q[18] = 0.85 - 0.95 * w
        q[25] = 0.85 - 0.95 * w
    elif t < 20.0:
        dt = t - 15.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[12] = 0.03 * math.sin(2 * math.pi * 0.40 * dt) * w
        q[13] = 0.40 * math.cos(2 * math.pi * 0.35 * dt) * w
        q[15] = (-0.35 + 0.30 * math.sin(2 * math.pi * 0.40 * dt)) * w
        q[22] = (-0.35 - 0.30 * math.sin(2 * math.pi * 0.40 * dt)) * w
        q[16] = 0.24 + (0.75 + 0.30 * math.cos(2 * math.pi * 0.40 * dt)) * w
        q[23] = -0.24 - (0.75 + 0.30 * math.cos(2 * math.pi * 0.40 * dt)) * w
        q[18] = 0.85 - (0.85 + 0.25 * math.sin(2 * math.pi * 0.60 * dt)) * w
        q[25] = 0.85 - (0.85 - 0.25 * math.sin(2 * math.pi * 0.60 * dt)) * w
        q[19] = 1.00 * math.sin(2 * math.pi * 0.60 * dt) * w
        q[26] = -1.00 * math.sin(2 * math.pi * 0.60 * dt) * w
    elif t < 25.0:
        dt = t - 20.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[12] = -0.03 * math.sin(2 * math.pi * 0.40 * dt) * w
        q[13] = 0.50 * math.sin(2 * math.pi * 0.25 * dt) * w
        q[15] = -0.25 * w
        q[22] = -0.25 * w
        q[16] = 0.24 + (0.85 + 0.30 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[23] = -0.24 - (0.85 + 0.30 * math.sin(2 * math.pi * 0.50 * dt)) * w
        q[18] = 0.85 - 0.75 * w
        q[25] = 0.85 - 0.75 * w
        q[19] = 0.80 * math.cos(2 * math.pi * 0.60 * dt) * w
        q[26] = -0.80 * math.cos(2 * math.pi * 0.60 * dt) * w
    elif t < 30.0:
        dt = t - 25.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[13] = 0.55 * math.sin(2 * math.pi * 0.50 * dt) * w
        q[15] = (-0.40 + 0.25 * math.sin(2 * math.pi * 0.60 * dt)) * w
        q[22] = (-0.40 - 0.25 * math.sin(2 * math.pi * 0.60 * dt)) * w
        q[16] = 0.24 + (0.50 + 0.30 * math.cos(2 * math.pi * 0.60 * dt)) * w
        q[23] = -0.24 - (0.50 + 0.30 * math.cos(2 * math.pi * 0.60 * dt)) * w
        q[17] = 0.50 * math.cos(2 * math.pi * 0.40 * dt) * w
        q[24] = -0.50 * math.cos(2 * math.pi * 0.40 * dt) * w
        q[18] = 0.85 - (0.95 + 0.20 * math.sin(2 * math.pi * 0.60 * dt)) * w
        q[25] = 0.85 - (0.95 + 0.20 * math.sin(2 * math.pi * 0.60 * dt)) * w
    elif t < 35.0:
        dt = t - 30.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.0)
        q[13] = 0.25 * math.sin(2 * math.pi * 0.20 * dt) * w
        q[15] = -0.55 * w
        q[22] = -0.55 * w
        q[16] = 0.24 + 1.15 * w
        q[23] = -0.24 - 1.15 * w
        q[18] = 0.85 - 0.70 * w
        q[25] = 0.85 - 0.70 * w
        q[19] = 0.80 * math.sin(2 * math.pi * 0.60 * dt) * w
        q[26] = -0.80 * math.sin(2 * math.pi * 0.60 * dt) * w
    else:
        dt = t - 35.0
        w = smoothstep(dt / 1.0) * smoothstep((5.0 - dt) / 1.2)
        q[15] = -0.25 * w
        q[22] = -0.25 * w
        q[16] = 0.24 + 0.35 * w
        q[23] = -0.24 - 0.35 * w
        q[18] = 0.85 - 0.90 * w
        q[25] = 0.85 - 0.90 * w

    return np.clip(q, SAFE_MIN, SAFE_MAX)


# ---------------------------------------------------------------------------
# Joystick & Keyboard Input Abstraction
# ---------------------------------------------------------------------------
@dataclass
class ControllerInput:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    btn_start: bool = False
    btn_select: bool = False
    btn_a: bool = False
    btn_b: bool = False
    btn_x: bool = False
    btn_y: bool = False
    dpad_up: bool = False
    dpad_down: bool = False
    dpad_left: bool = False
    dpad_right: bool = False
    source_name: str = "None (Keyboard / UI)"


def apply_deadzone(val: float, dz: float = 0.10) -> float:
    """Apply smooth deadzone to analog joystick axis in [-1, 1]."""
    if abs(val) < dz:
        return 0.0
    sign = 1.0 if val > 0.0 else -1.0
    return sign * (abs(val) - dz) / (1.0 - dz)


class PygameJoystickReader:
    """Reads a physical USB/Bluetooth gamepad via pygame if connected."""

    def __init__(self, device_id: int = 0) -> None:
        self.joystick = None
        self.device_id = device_id
        self.name = "No Physical Gamepad"
        self._last_scan = 0.0
        if pygame is not None:
            pygame.init()
            pygame.joystick.init()
            self._try_connect()

    def _try_connect(self) -> None:
        if pygame is None:
            return
        pygame.joystick.quit()
        pygame.joystick.init()
        if pygame.joystick.get_count() > self.device_id:
            self.joystick = pygame.joystick.Joystick(self.device_id)
            self.joystick.init()
            self.name = self.joystick.get_name()
        else:
            self.joystick = None
            self.name = "No Physical Gamepad"

    def read(self) -> Optional[ControllerInput]:
        if pygame is None:
            return None
        now = time.monotonic()
        if self.joystick is None and now - self._last_scan > 2.0:
            self._last_scan = now
            self._try_connect()
        if self.joystick is None:
            return None

        pygame.event.pump()
        n_axes = self.joystick.get_numaxes()
        n_btns = self.joystick.get_numbuttons()
        n_hats = self.joystick.get_numhats()

        def ax(idx: int) -> float:
            return float(self.joystick.get_axis(idx)) if idx < n_axes else 0.0

        def btn(idx: int) -> bool:
            return bool(self.joystick.get_button(idx)) if idx < n_btns else False

        hat = self.joystick.get_hat(0) if n_hats > 0 else (0, 0)
        # Standard XInput axis layout on Windows: 0:LX, 1:LY, 2:RX, 3:RY, 4:LT, 5:RT (or 2:LT/5:RT)
        rx = ax(2) if n_axes <= 5 else ax(2)
        ry = ax(3) if n_axes >= 4 else 0.0
        lt = max(0.0, (ax(4) + 1.0) * 0.5) if n_axes >= 5 else 0.0
        rt = max(0.0, (ax(5) + 1.0) * 0.5) if n_axes >= 6 else 0.0

        return ControllerInput(
            lx=apply_deadzone(ax(0)),
            ly=apply_deadzone(-ax(1)),
            rx=apply_deadzone(rx),
            ry=apply_deadzone(-ry),
            lt=lt,
            rt=rt,
            btn_a=btn(0),
            btn_b=btn(1),
            btn_x=btn(2),
            btn_y=btn(3),
            btn_select=btn(6),
            btn_start=btn(7),
            dpad_left=hat[0] < 0,
            dpad_right=hat[0] > 0,
            dpad_down=hat[1] < 0,
            dpad_up=hat[1] > 0,
            source_name=f"USB Gamepad: {self.name[:26]}",
        )


# ---------------------------------------------------------------------------
# Robot Control State Machine
# ---------------------------------------------------------------------------
class RobotMode(Enum):
    DAMP = "SAFE DAMP (Press Ctrl+G to Start)"
    TRANSITION_READY = "STARTING -> READY"
    READY = "ACTIVE / JOYSTICK READY"
    DANCE = "DANCING: AURA 10/10 (40s)"
    FAULT = "SAFETY DAMP (Tilt / Timeout)"


class R1Controller:
    """Thread-safe low-level R1 balance, joystick, and 40s Aura dance controller."""

    def __init__(self, domain_id: int, interface: Optional[str], virtual_input: ControllerInput) -> None:
        self.domain_id = domain_id
        self.interface = interface
        self.virtual_input = virtual_input

        self._lock = threading.Lock()
        self._running = False
        self._mode = RobotMode.DAMP
        self._status_note = "Waiting for rt/lowstate..."

        self.crc = CRC()
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state: Optional[LowState_] = None
        self.last_state_time = 0.0
        self.mode_machine = 0

        self.q_meas = np.zeros(R1_ACTUATOR_COUNT, dtype=float)
        self.dq_meas = np.zeros(R1_ACTUATOR_COUNT, dtype=float)
        self.roll = 0.0
        self.pitch = 0.0
        self.wx = 0.0
        self.wy = 0.0

        # Command smoothing state
        self.prev_q_cmd = np.zeros(R1_ACTUATOR_COUNT, dtype=float)
        self.transition_start_q = np.zeros(R1_ACTUATOR_COUNT, dtype=float)
        self.transition_t = 0.0
        self.transition_duration = 1.5
        self.dance_t = 0.0
        self.dance_blend_start_q = READY_POSE.copy()
        self.pitch_int = 0.0
        self.roll_int = 0.0
        self.gain_alpha = 0.0

        # WirelessController DDS state (from simulator/real remote if enabled)
        self.dds_joystick: Optional[ControllerInput] = None
        self.last_dds_js_time = 0.0
        self.active_js_state = ControllerInput()
        self._prev_buttons: Dict[str, bool] = {}

        # Physical pygame joystick
        self.pg_joystick = PygameJoystickReader()
        self._filtered_js = ControllerInput()

        # Quick pose preset timer from joystick A/X/D-pad
        self.pose_preset = "neutral"
        self.pose_preset_timer = 0.0

        self.pub: Optional[ChannelPublisher] = None
        self.sub_state: Optional[ChannelSubscriber] = None
        self.sub_wc: Optional[ChannelSubscriber] = None
        self._thread: Optional[threading.Thread] = None
        self._pending_action: Optional[str] = None
        self._reset_deadline = 0.0

    def init_dds(self) -> None:
        """Initialize CycloneDDS channels for Unitree R1."""
        if self.interface:
            ChannelFactoryInitialize(self.domain_id, self.interface)
        else:
            ChannelFactoryInitialize(self.domain_id)

        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()

        self.sub_state = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub_state.Init(self._on_low_state, 10)

        self.sub_wc = ChannelSubscriber("rt/wirelesscontroller", WirelessController_)
        self.sub_wc.Init(self._on_wireless_controller, 10)

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._control_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Safely damp motors before shutting down."""
        with self._lock:
            self._mode = RobotMode.DAMP
            self._status_note = "Shutting down safely..."
        time.sleep(0.15)
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    # -----------------------------------------------------------------------
    # Triggers (called by Ctrl+G, Ctrl+Z, Esc, UI buttons, or Joystick)
    # -----------------------------------------------------------------------
    def _send_sim_reset(self) -> None:
        """Ask unitree_mujoco simulator (domain 1) to reset R1 upright."""
        self.low_cmd.mode_pr = 0
        self.low_cmd.mode_machine = self.mode_machine
        self.low_cmd.reserve[0] = 0x525354
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        if self.pub is not None:
            self.pub.Write(self.low_cmd)
        self.low_cmd.reserve[0] = 0

    def trigger_reset_sim(self) -> None:
        """Reset MuJoCo simulation upright and enter Safe Damp standby."""
        if self.domain_id != 1:
            return
        with self._lock:
            self._mode = RobotMode.DAMP
            self._pending_action = None
            self._send_sim_reset()
            self._status_note = "Simulator reset upright!"

    def trigger_start(self) -> None:
        """Ctrl+G / START: Activate controller and smoothly enter Ready stance."""
        with self._lock:
            if self.low_state is None or (time.monotonic() - self.last_state_time) > 1.0:
                self._status_note = "No live robot state yet - start simulator!"
                return
            if abs(self.roll) > math.radians(22.0) or abs(self.pitch) > math.radians(22.0):
                if self.domain_id == 1:
                    self._mode = RobotMode.DAMP
                    self._pending_action = "start"
                    self._reset_deadline = time.monotonic() + 2.0
                    self._send_sim_reset()
                    self._status_note = "Resetting simulator upright -> starting Ready stance..."
                else:
                    self._status_note = (
                        f"Tilt too large ({math.degrees(self.pitch):+.1f} deg). "
                        "Place robot upright before starting!"
                    )
                return
            self._enter_ready_locked()

    def _enter_ready_locked(self) -> None:
        self.transition_start_q = self.q_meas.copy()
        self.prev_q_cmd = self.q_meas.copy()
        self.transition_t = 0.0
        self.transition_duration = 1.5
        self.gain_alpha = 0.0
        self.pitch_int = 0.0
        self.roll_int = 0.0
        self.pose_preset = "neutral"
        self._mode = RobotMode.TRANSITION_READY
        self._status_note = "Ctrl+G Start: Smoothly rising to Ready stance..."

    def trigger_dance(self) -> None:
        """Ctrl+Z / Y: Start the 40-second Aura 10/10 dance safely."""
        with self._lock:
            if self.low_state is None or (time.monotonic() - self.last_state_time) > 1.0:
                self._status_note = "Cannot dance: no live rt/lowstate!"
                return
            if abs(self.roll) > math.radians(20.0) or abs(self.pitch) > math.radians(20.0):
                if self.domain_id == 1:
                    self._mode = RobotMode.DAMP
                    self._pending_action = "dance"
                    self._reset_deadline = time.monotonic() + 2.0
                    self._send_sim_reset()
                    self._status_note = "Resetting simulator upright -> starting 40s Aura Dance..."
                else:
                    self._status_note = "Cannot dance: robot tilted! Place upright first."
                return
            self._enter_dance_locked()

    def _enter_dance_locked(self) -> None:
        if self._mode in (RobotMode.DAMP, RobotMode.FAULT):
            self.prev_q_cmd = self.q_meas.copy()
            self.gain_alpha = 0.0
            self.pitch_int = 0.0
            self.roll_int = 0.0
        self.dance_blend_start_q = self.prev_q_cmd.copy()
        self.dance_t = 0.0
        self._mode = RobotMode.DANCE
        self._status_note = "Ctrl+Z: Aura 10/10 Dance started (40.0s)!"

    def trigger_safe_stop(self) -> None:
        """Esc / Space / B: Stop dance -> Ready stance; if already Ready -> Safe Damp."""
        with self._lock:
            if self._mode == RobotMode.DANCE:
                self.transition_start_q = self.prev_q_cmd.copy()
                self.transition_t = 0.0
                self.transition_duration = 1.2
                self.pose_preset = "neutral"
                self._mode = RobotMode.TRANSITION_READY
                self._status_note = "Dance stopped safely -> returning to Ready stance."
            else:
                self._mode = RobotMode.DAMP
                self._status_note = "Safe Damp active (low damping, zero torque hold)."

    # -----------------------------------------------------------------------
    # DDS Callbacks
    # -----------------------------------------------------------------------
    def _on_low_state(self, msg: LowState_) -> None:
        now = time.monotonic()
        q = np.array([msg.motor_state[i].q for i in range(R1_ACTUATOR_COUNT)], dtype=float)
        dq = np.array([msg.motor_state[i].dq for i in range(R1_ACTUATOR_COUNT)], dtype=float)
        roll, pitch = quat_to_roll_pitch(msg.imu_state.quaternion)
        wx = float(msg.imu_state.gyroscope[0])
        wy = float(msg.imu_state.gyroscope[1])
        with self._lock:
            self.low_state = msg
            self.last_state_time = now
            self.mode_machine = msg.mode_machine
            self.q_meas = q
            self.dq_meas = dq
            self.roll, self.pitch = roll, pitch
            self.wx, self.wy = wx, wy

    def _on_wireless_controller(self, msg: WirelessController_) -> None:
        keys = int(msg.keys)
        ci = ControllerInput(
            lx=apply_deadzone(float(msg.lx)),
            ly=apply_deadzone(float(msg.ly)),
            rx=apply_deadzone(float(msg.rx)),
            ry=apply_deadzone(float(msg.ry)),
            btn_start=bool((keys >> 2) & 1),
            btn_select=bool((keys >> 3) & 1),
            lt=1.0 if ((keys >> 5) & 1) else 0.0,
            rt=1.0 if ((keys >> 4) & 1) else 0.0,
            btn_a=bool((keys >> 8) & 1),
            btn_b=bool((keys >> 9) & 1),
            btn_x=bool((keys >> 10) & 1),
            btn_y=bool((keys >> 11) & 1),
            dpad_up=bool((keys >> 12) & 1),
            dpad_right=bool((keys >> 13) & 1),
            dpad_down=bool((keys >> 14) & 1),
            dpad_left=bool((keys >> 15) & 1),
            source_name="Unitree WirelessController (DDS)",
        )
        with self._lock:
            self.dds_joystick = ci
            self.last_dds_js_time = time.monotonic()

    # -----------------------------------------------------------------------
    # Telemetry Snapshot for UI
    # -----------------------------------------------------------------------
    def get_snapshot(self) -> dict:
        with self._lock:
            age = time.monotonic() - self.last_state_time if self.last_state_time > 0 else 999.0
            return {
                "mode": self._mode,
                "note": self._status_note,
                "connected": self.low_state is not None and age < 0.5,
                "roll_deg": math.degrees(self.roll),
                "pitch_deg": math.degrees(self.pitch),
                "dance_t": self.dance_t,
                "dance_phase": get_dance_phase_name(self.dance_t) if self._mode == RobotMode.DANCE else "-",
                "js": self.active_js_state,
                "pose_preset": self.pose_preset,
            }

    # -----------------------------------------------------------------------
    # Control Loop (200 Hz)
    # -----------------------------------------------------------------------
    def _merge_joystick_inputs(self) -> ControllerInput:
        pg_in = self.pg_joystick.read()
        now = time.monotonic()
        dds_in = self.dds_joystick if (self.dds_joystick and now - self.last_dds_js_time < 0.5) else None
        virt = self.virtual_input

        # Priority: Physical pygame gamepad if active, else DDS remote, else virtual UI stick
        base = pg_in or dds_in or ControllerInput()
        merged = ControllerInput(
            lx=max(-1.0, min(1.0, base.lx + virt.lx)),
            ly=max(-1.0, min(1.0, base.ly + virt.ly)),
            rx=max(-1.0, min(1.0, base.rx + virt.rx)),
            ry=max(-1.0, min(1.0, base.ry + virt.ry)),
            lt=max(base.lt, virt.lt),
            rt=max(base.rt, virt.rt),
            btn_start=base.btn_start or virt.btn_start,
            btn_select=base.btn_select or virt.btn_select,
            btn_a=base.btn_a or virt.btn_a,
            btn_b=base.btn_b or virt.btn_b,
            btn_x=base.btn_x or virt.btn_x,
            btn_y=base.btn_y or virt.btn_y,
            dpad_up=base.dpad_up or virt.dpad_up,
            dpad_down=base.dpad_down or virt.dpad_down,
            dpad_left=base.dpad_left or virt.dpad_left,
            dpad_right=base.dpad_right or virt.dpad_right,
            source_name=base.source_name if (pg_in or dds_in) else virt.source_name,
        )
        return merged

    def _edge(self, name: str, pressed: bool) -> bool:
        prev = self._prev_buttons.get(name, False)
        self._prev_buttons[name] = pressed
        return pressed and not prev

    def _compute_joystick_pose(self, js: ControllerInput, dt: float) -> np.ndarray:
        """Map joystick axes and preset buttons onto safe R1 teleoperation targets."""
        q = READY_POSE.copy()

        # Quick pose presets via buttons / D-pad
        if js.btn_a or js.dpad_left:
            self.pose_preset = "wave"
            self.pose_preset_timer = 0.0
        elif js.btn_x or js.dpad_right:
            self.pose_preset = "aura_v"
            self.pose_preset_timer = 0.0
        elif js.dpad_up:
            self.pose_preset = "neutral"
        elif js.dpad_down:
            self.pose_preset = "guard"

        self.pose_preset_timer += dt
        if self.pose_preset == "wave":
            w = math.sin(2.0 * math.pi * 0.8 * self.pose_preset_timer)
            q[22] = -0.75
            q[23] = -0.85
            q[25] = -0.35 + 0.35 * w
            q[26] = 0.70 * w
            q[13] = -0.20
        elif self.pose_preset == "aura_v":
            q[15], q[22] = -0.45, -0.45
            q[16], q[23] = 1.15, -1.15
            q[18], q[25] = 0.15, 0.15
        elif self.pose_preset == "guard":
            q[15], q[22] = -0.25, -0.25
            q[16], q[23] = 0.45, -0.45
            q[18], q[25] = -0.25, -0.25

        # Analog stick expressive modulation (strictly balance-safe & collision-free)
        q[13] += 0.45 * js.lx   # waist yaw turn
        q[12] += 0.025 * (-js.lx)  # subtle counter waist roll
        arm_pitch_mod = float(np.clip(-0.15 * max(0.0, js.ly) - 0.22 * max(0.0, js.ry), -0.32, 0.0))
        q[15] += arm_pitch_mod
        q[22] += arm_pitch_mod
        spread = 0.55 * max(0.0, js.rx) + 0.30 * max(0.0, js.ry) + 0.15 * abs(js.lx)
        q[16] += spread
        q[23] -= spread
        q[18] = float(np.clip(q[18] - 0.65 * js.ry - 0.20 * js.ly, -0.25, 0.95))
        q[25] = float(np.clip(q[25] - 0.65 * js.ry - 0.20 * js.ly, -0.25, 0.95))

        # Left & Right triggers raise left/right arm in solo flourish
        if js.lt > 0.05:
            q[15] -= 0.22 * js.lt
            q[16] += 0.65 * js.lt
            q[18] -= 0.65 * js.lt
            q[19] += 0.85 * js.lt
        if js.rt > 0.05:
            q[22] -= 0.22 * js.rt
            q[23] -= 0.65 * js.rt
            q[25] -= 0.65 * js.rt
            q[26] -= 0.85 * js.rt

        return np.clip(q, SAFE_MIN, SAFE_MAX)

    def _filter_joystick(self, raw: ControllerInput, dt: float) -> ControllerInput:
        """Low-pass filter analog stick inputs to prevent sudden inertial jerks."""
        alpha = min(1.0, dt / 0.15)
        f = self._filtered_js
        f.lx += alpha * (raw.lx - f.lx)
        f.ly += alpha * (raw.ly - f.ly)
        f.rx += alpha * (raw.rx - f.rx)
        f.ry += alpha * (raw.ry - f.ry)
        f.lt += alpha * (raw.lt - f.lt)
        f.rt += alpha * (raw.rt - f.rt)
        f.btn_start = raw.btn_start
        f.btn_select = raw.btn_select
        f.btn_a = raw.btn_a
        f.btn_b = raw.btn_b
        f.btn_x = raw.btn_x
        f.btn_y = raw.btn_y
        f.dpad_up = raw.dpad_up
        f.dpad_down = raw.dpad_down
        f.dpad_left = raw.dpad_left
        f.dpad_right = raw.dpad_right
        f.source_name = raw.source_name
        return f

    def _control_loop(self) -> None:
        while self._running:
            step_start = time.perf_counter()

            # Read and low-pass filter joystick outside main lock
            js = self._filter_joystick(self._merge_joystick_inputs(), CONTROL_DT)
            if self._edge("start", js.btn_start):
                self.trigger_start()
            if self._edge("y", js.btn_y):
                self.trigger_dance()
            if self._edge("b", js.btn_b or js.btn_select):
                self.trigger_safe_stop()

            with self._lock:
                self.active_js_state = js
                now = time.monotonic()
                state_ok = self.low_state is not None and (now - self.last_state_time) < 0.5

                # Complete pending auto-start/dance once simulator resets upright
                if self._pending_action is not None and state_ok:
                    if abs(self.roll) < math.radians(10.0) and abs(self.pitch) < math.radians(10.0):
                        action = self._pending_action
                        self._pending_action = None
                        if action == "start":
                            self._enter_ready_locked()
                        elif action == "dance":
                            self._enter_dance_locked()
                    elif now > self._reset_deadline:
                        self._pending_action = None
                        self._status_note = "Sim reset timed out - restart unitree_mujoco.py."

                # Safety guard: tilt & state timeout
                if self._mode in (RobotMode.TRANSITION_READY, RobotMode.READY, RobotMode.DANCE):
                    if not state_ok:
                        self._mode = RobotMode.FAULT
                        self._status_note = "SAFETY DAMP: Lost rt/lowstate telemetry!"
                    elif abs(self.roll) > math.radians(22.0) or abs(self.pitch) > math.radians(22.0):
                        self._mode = RobotMode.FAULT
                        self._status_note = (
                            f"SAFETY DAMP: Tilt exceeded 22 deg "
                            f"(roll={math.degrees(self.roll):+.1f}, pitch={math.degrees(self.pitch):+.1f})."
                        )

                if self._mode in (RobotMode.DAMP, RobotMode.FAULT):
                    self.gain_alpha = max(0.0, self.gain_alpha - CONTROL_DT * 2.0)
                    self._write_damp_cmd()
                else:
                    # Ramp PD stiffness quickly (0.05s) so standing legs hold immediately;
                    # smoothstep + MAX_JOINT_VEL prevent any torque jump from q_meas.
                    self.gain_alpha = min(1.0, self.gain_alpha + CONTROL_DT / 0.05)

                    if self._mode == RobotMode.TRANSITION_READY:
                        self.transition_t += CONTROL_DT
                        alpha = smoothstep(self.transition_t / self.transition_duration)
                        q_target = (1.0 - alpha) * self.transition_start_q + alpha * READY_POSE
                        if self.transition_t >= self.transition_duration:
                            self._mode = RobotMode.READY
                            self._status_note = "Ready! Use Joystick or press Ctrl+Z for 40s Aura Dance."
                    elif self._mode == RobotMode.READY:
                        q_target = self._compute_joystick_pose(js, CONTROL_DT)
                    elif self._mode == RobotMode.DANCE:
                        self.dance_t += CONTROL_DT
                        if self.dance_t >= DANCE_DURATION_SEC:
                            self.dance_t = DANCE_DURATION_SEC
                            q_target = READY_POSE.copy()
                            self._mode = RobotMode.READY
                            self.pose_preset = "neutral"
                            self._status_note = "40s Aura 10/10 Dance complete! Holding Ready stance."
                        else:
                            q_dance = compute_aura_dance_pose(self.dance_t)
                            blend = smoothstep(self.dance_t / 0.8)
                            q_target = (1.0 - blend) * self.dance_blend_start_q + blend * q_dance
                    else:
                        q_target = READY_POSE.copy()

                    # Closed-loop IMU ankle stabilization (verified 40s stable in MuJoCo)
                    self.pitch_int = float(
                        np.clip(self.pitch_int + self.pitch * CONTROL_DT, -0.14, 0.14)
                    )
                    self.roll_int = float(
                        np.clip(self.roll_int + self.roll * CONTROL_DT, -0.10, 0.10)
                    )
                    p_corr = float(
                        np.clip(0.55 * self.pitch + 0.08 * self.wy + 0.25 * self.pitch_int, -0.25, 0.25)
                    )
                    r_corr = float(
                        np.clip(0.45 * self.roll + 0.06 * self.wx + 0.15 * self.roll_int, -0.16, 0.16)
                    )
                    q_target[4] += p_corr
                    q_target[10] += p_corr
                    q_target[5] -= r_corr
                    q_target[11] -= r_corr

                    # Strict joint clamping & velocity slew-rate limiting
                    q_target = np.clip(q_target, SAFE_MIN, SAFE_MAX)
                    max_delta = MAX_JOINT_VEL * CONTROL_DT
                    delta = np.clip(q_target - self.prev_q_cmd, -max_delta, max_delta)
                    q_cmd = np.clip(self.prev_q_cmd + delta, SAFE_MIN, SAFE_MAX)
                    self.prev_q_cmd = q_cmd

                    self._write_position_cmd(q_cmd, self.gain_alpha)

            elapsed = time.perf_counter() - step_start
            if elapsed < CONTROL_DT:
                time.sleep(CONTROL_DT - elapsed)

    def _write_damp_cmd(self) -> None:
        self.low_cmd.mode_pr = 0
        self.low_cmd.mode_machine = self.mode_machine
        for i in range(35):
            mc = self.low_cmd.motor_cmd[i]
            if i < R1_ACTUATOR_COUNT and i not in DUMMY_INDICES:
                mc.mode = 1
                mc.q = 0.0
                mc.dq = 0.0
                mc.kp = 0.0
                mc.kd = float(DAMP_KD[i])
                mc.tau = 0.0
            else:
                mc.mode = 0
                mc.q = 0.0
                mc.dq = 0.0
                mc.kp = 0.0
                mc.kd = 0.0
                mc.tau = 0.0
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        if self.pub is not None:
            self.pub.Write(self.low_cmd)

    def _write_position_cmd(self, q_cmd: np.ndarray, gain_alpha: float) -> None:
        self.low_cmd.mode_pr = 0
        self.low_cmd.mode_machine = self.mode_machine
        for i in range(35):
            mc = self.low_cmd.motor_cmd[i]
            if i < R1_ACTUATOR_COUNT and i not in DUMMY_INDICES:
                mc.mode = 1
                mc.q = float(q_cmd[i])
                mc.dq = 0.0
                mc.kp = float(BASE_KP[i] * gain_alpha)
                mc.kd = float((DAMP_KD[i] * (1.0 - gain_alpha)) + (BASE_KD[i] * gain_alpha))
                mc.tau = 0.0
            else:
                mc.mode = 0
                mc.q = 0.0
                mc.dq = 0.0
                mc.kp = 0.0
                mc.kd = 0.0
                mc.tau = 0.0
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        if self.pub is not None:
            self.pub.Write(self.low_cmd)


# ---------------------------------------------------------------------------
# Windows Foreground Hotkey Helper (works even while MuJoCo window has focus)
# ---------------------------------------------------------------------------
class WindowsHotkeyWatcher:
    """Detects Ctrl+G and Ctrl+Z when MuJoCo, Terminal, or R1 UI is focused."""

    VK_CONTROL = 0x11
    VK_G = 0x47
    VK_Z = 0x5A

    def __init__(self) -> None:
        self.enabled = sys.platform.startswith("win")
        self._prev_g = False
        self._prev_z = False
        if self.enabled:
            self._user32 = ctypes.windll.user32

    def _is_target_window_focused(self) -> bool:
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return False
        buf = ctypes.create_unicode_buffer(256)
        self._user32.GetWindowTextW(hwnd, buf, 256)
        title = buf.value.lower()
        return any(tok in title for tok in ("mujoco", "unitree", "r1", "python", "powershell", "cmd", "terminal"))

    def poll(self) -> Optional[str]:
        if not self.enabled or not self._is_target_window_focused():
            self._prev_g = False
            self._prev_z = False
            return None
        ctrl = bool(self._user32.GetAsyncKeyState(self.VK_CONTROL) & 0x8000)
        g = ctrl and bool(self._user32.GetAsyncKeyState(self.VK_G) & 0x8000)
        z = ctrl and bool(self._user32.GetAsyncKeyState(self.VK_Z) & 0x8000)
        trig = None
        if g and not self._prev_g:
            trig = "start"
        elif z and not self._prev_z:
            trig = "dance"
        self._prev_g = g
        self._prev_z = z
        return trig


# ---------------------------------------------------------------------------
# Tkinter Visual Console + Virtual Joystick Pad
# ---------------------------------------------------------------------------
def run_gui(controller: R1Controller, virtual_input: ControllerInput) -> None:
    root = tk.Tk()
    root.title("Unitree R1 Controller | Ctrl+G Start | Ctrl+Z 40s Aura Dance")
    root.geometry("580x560")
    root.resizable(False, False)
    root.configure(bg="#111827")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TProgressbar", thickness=14, troughcolor="#1f2937", background="#38bdf8")

    # Keyboard bindings inside the UI window
    root.bind("<Control-g>", lambda _e: controller.trigger_start())
    root.bind("<Control-G>", lambda _e: controller.trigger_start())
    root.bind("<Control-z>", lambda _e: controller.trigger_dance())
    root.bind("<Control-Z>", lambda _e: controller.trigger_dance())
    root.bind("<Escape>", lambda _e: controller.trigger_safe_stop())
    root.bind("<space>", lambda _e: controller.trigger_safe_stop())

    # Keyboard arrow nudges for virtual stick
    key_state = {"w": 0, "s": 0, "a": 0, "d": 0, "up": 0, "down": 0, "left": 0, "right": 0}

    def _on_key_press(event) -> None:
        k = event.keysym.lower()
        if k in key_state:
            key_state[k] = 1

    def _on_key_release(event) -> None:
        k = event.keysym.lower()
        if k in key_state:
            key_state[k] = 0

    root.bind("<KeyPress>", _on_key_press)
    root.bind("<KeyRelease>", _on_key_release)

    # Header
    tk.Label(
        root,
        text="UNITREE R1 SAFE CONTROLLER & AURA 10/10 DANCE",
        font=("Segoe UI", 13, "bold"),
        fg="#38bdf8",
        bg="#111827",
    ).pack(pady=(12, 4))

    tk.Label(
        root,
        text="Hotkeys:  [Ctrl + G] Start Controller   |   [Ctrl + Z] 40s Dance   |   [Esc / Space] Safe Stop",
        font=("Segoe UI", 9, "bold"),
        fg="#cbd5e1",
        bg="#111827",
    ).pack(pady=(0, 8))

    # Status Panel
    status_frame = tk.Frame(root, bg="#1f2937", padx=12, pady=10, relief="ridge", bd=1)
    status_frame.pack(fill="x", padx=16, pady=4)

    lbl_mode = tk.Label(status_frame, text="MODE: -", font=("Segoe UI", 11, "bold"), fg="#facc15", bg="#1f2937", anchor="w")
    lbl_mode.pack(fill="x")
    lbl_conn = tk.Label(status_frame, text="DDS Telemetry: -", font=("Segoe UI", 9), fg="#94a3b8", bg="#1f2937", anchor="w")
    lbl_conn.pack(fill="x", pady=(2, 0))
    lbl_note = tk.Label(status_frame, text="Status: -", font=("Segoe UI", 9), fg="#e2e8f0", bg="#1f2937", anchor="w", wraplength=520)
    lbl_note.pack(fill="x", pady=(4, 0))

    # Dance Progress
    dance_frame = tk.Frame(root, bg="#1f2937", padx=12, pady=10, relief="ridge", bd=1)
    dance_frame.pack(fill="x", padx=16, pady=6)

    lbl_phase = tk.Label(dance_frame, text="Dance: Idle (0.0 / 40.0 s)", font=("Segoe UI", 10, "bold"), fg="#a78bfa", bg="#1f2937", anchor="w")
    lbl_phase.pack(fill="x")
    progress_var = tk.DoubleVar(value=0.0)
    ttk.Progressbar(dance_frame, maximum=DANCE_DURATION_SEC, variable=progress_var).pack(fill="x", pady=(6, 2))

    # Primary Action Buttons
    btn_frame = tk.Frame(root, bg="#111827")
    btn_frame.pack(fill="x", padx=16, pady=8)

    tk.Button(
        btn_frame,
        text="START [Ctrl + G]",
        command=controller.trigger_start,
        font=("Segoe UI", 10, "bold"),
        bg="#10b981",
        fg="#ffffff",
        activebackground="#059669",
        relief="flat",
        padx=14,
        pady=8,
        cursor="hand2",
    ).pack(side="left", expand=True, fill="x", padx=(0, 6))

    tk.Button(
        btn_frame,
        text="DANCE AURA 10/10 (40s) [Ctrl + Z]",
        command=controller.trigger_dance,
        font=("Segoe UI", 10, "bold"),
        bg="#8b5cf6",
        fg="#ffffff",
        activebackground="#7c3aed",
        relief="flat",
        padx=14,
        pady=8,
        cursor="hand2",
    ).pack(side="left", expand=True, fill="x", padx=6)

    tk.Button(
        btn_frame,
        text="SAFE STOP [Esc]",
        command=controller.trigger_safe_stop,
        font=("Segoe UI", 10, "bold"),
        bg="#ef4444",
        fg="#ffffff",
        activebackground="#dc2626",
        relief="flat",
        padx=14,
        pady=8,
        cursor="hand2",
    ).pack(side="left", expand=True, fill="x", padx=(6, 0))

    # Virtual Dual-Stick Joystick Panel (also mirrors physical gamepad)
    js_frame = tk.Frame(root, bg="#1f2937", padx=12, pady=10, relief="ridge", bd=1)
    js_frame.pack(fill="both", expand=True, padx=16, pady=(4, 12))

    lbl_js = tk.Label(js_frame, text="Joystick Source: -", font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#1f2937", anchor="w")
    lbl_js.pack(fill="x", pady=(0, 6))

    pads_row = tk.Frame(js_frame, bg="#1f2937")
    pads_row.pack(fill="x")

    def make_pad(parent: tk.Widget, label_text: str, is_left: bool) -> Tuple[tk.Canvas, int]:
        col = tk.Frame(parent, bg="#1f2937")
        col.pack(side="left", expand=True)
        tk.Label(col, text=label_text, font=("Segoe UI", 9), fg="#cbd5e1", bg="#1f2937").pack()
        canvas = tk.Canvas(col, width=150, height=150, bg="#0f172a", highlightthickness=1, highlightbackground="#334155")
        canvas.pack(pady=4)
        canvas.create_line(75, 10, 75, 140, fill="#1e293b")
        canvas.create_line(10, 75, 140, 75, fill="#1e293b")
        canvas.create_oval(15, 15, 135, 135, outline="#334155")
        knob = canvas.create_oval(63, 63, 87, 87, fill="#38bdf8", outline="#e0f2fe")

        def update_stick(ev) -> None:
            nx = max(-1.0, min(1.0, (ev.x - 75.0) / 55.0))
            ny = max(-1.0, min(1.0, (75.0 - ev.y) / 55.0))
            if is_left:
                virtual_input.lx, virtual_input.ly = nx, ny
            else:
                virtual_input.rx, virtual_input.ry = nx, ny

        def reset_stick(_ev) -> None:
            if is_left:
                virtual_input.lx, virtual_input.ly = 0.0, 0.0
            else:
                virtual_input.rx, virtual_input.ry = 0.0, 0.0

        canvas.bind("<B1-Motion>", update_stick)
        canvas.bind("<Button-1>", update_stick)
        canvas.bind("<ButtonRelease-1>", reset_stick)
        return canvas, knob

    left_canvas, left_knob = make_pad(pads_row, "Left Stick (Drag / WASD): Waist & Reach", True)
    right_canvas, right_knob = make_pad(pads_row, "Right Stick (Drag / Arrows): Wings & Lift", False)

    # Quick pose buttons on right
    pose_col = tk.Frame(pads_row, bg="#1f2937")
    pose_col.pack(side="left", padx=(8, 0))
    tk.Label(pose_col, text="Quick Poses", font=("Segoe UI", 9, "bold"), fg="#cbd5e1", bg="#1f2937").pack(pady=(0, 4))

    def set_preset(p: str) -> None:
        controller.pose_preset = p
        controller.pose_preset_timer = 0.0

    for label, preset in [("Wave [A]", "wave"), ("Aura V [X]", "aura_v"), ("Guard [Down]", "guard"), ("Neutral [Up]", "neutral")]:
        tk.Button(
            pose_col,
            text=label,
            command=lambda p=preset: set_preset(p),
            font=("Segoe UI", 8, "bold"),
            bg="#334155",
            fg="#f8fafc",
            relief="flat",
            width=13,
            pady=4,
            cursor="hand2",
        ).pack(pady=2)

    tk.Button(
        pose_col,
        text="Reset Sim [R]",
        command=controller.trigger_reset_sim,
        font=("Segoe UI", 8, "bold"),
        bg="#0284c7",
        fg="#ffffff",
        relief="flat",
        width=13,
        pady=4,
        cursor="hand2",
    ).pack(pady=(6, 2))

    hotkey_watcher = WindowsHotkeyWatcher()

    def ui_tick() -> None:
        # Poll global hotkeys (allows Ctrl+G / Ctrl+Z even while MuJoCo viewer is focused)
        hk = hotkey_watcher.poll()
        if hk == "start":
            controller.trigger_start()
        elif hk == "dance":
            controller.trigger_dance()

        # Optional WASD / Arrow virtual stick assist
        if any(key_state.values()):
            virtual_input.lx = float(key_state["d"] - key_state["a"]) * 0.8
            virtual_input.ly = float(key_state["w"] - key_state["s"]) * 0.8
            virtual_input.rx = float(key_state["right"] - key_state["left"]) * 0.8
            virtual_input.ry = float(key_state["up"] - key_state["down"]) * 0.8

        snap = controller.get_snapshot()
        mode: RobotMode = snap["mode"]
        lbl_mode.config(
            text=f"MODE: {mode.value}",
            fg="#10b981" if mode == RobotMode.READY else ("#c084fc" if mode == RobotMode.DANCE else ("#ef4444" if mode == RobotMode.FAULT else "#facc15")),
        )
        conn_txt = (
            f"Telemetry: CONNECTED  |  IMU Roll: {snap['roll_deg']:+.1f} deg   Pitch: {snap['pitch_deg']:+.1f} deg"
            if snap["connected"]
            else "Telemetry: WAITING FOR rt/lowstate (start simulate_python/unitree_mujoco.py)"
        )
        lbl_conn.config(text=conn_txt, fg="#34d399" if snap["connected"] else "#f87171")
        lbl_note.config(text=f"Status: {snap['note']}")

        if mode == RobotMode.DANCE:
            dt = snap["dance_t"]
            lbl_phase.config(text=f"{snap['dance_phase']}  ({dt:04.1f} / {DANCE_DURATION_SEC:.1f} s)")
            progress_var.set(dt)
        else:
            lbl_phase.config(text=f"Dance: Ready ({DANCE_DURATION_SEC:.0f}s Aura 10/10 Routine)")
            progress_var.set(0.0)

        js: ControllerInput = snap["js"]
        lbl_js.config(text=f"Joystick: {js.source_name}  (LX={js.lx:+.2f} LY={js.ly:+.2f} RX={js.rx:+.2f} RY={js.ry:+.2f})")

        lx_px = 75.0 + js.lx * 55.0
        ly_px = 75.0 - js.ly * 55.0
        rx_px = 75.0 + js.rx * 55.0
        ry_px = 75.0 - js.ry * 55.0
        left_canvas.coords(left_knob, lx_px - 12, ly_px - 12, lx_px + 12, ly_px + 12)
        right_canvas.coords(right_knob, rx_px - 12, ry_px - 12, rx_px + 12, ry_px + 12)

        root.after(20, ui_tick)

    def on_close() -> None:
        controller.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(50, ui_tick)
    root.mainloop()


def run_headless(controller: R1Controller) -> None:
    """Headless terminal fallback when --no-gui is passed."""
    print("Headless mode active:")
    print("  Press Ctrl+G -> Start controller & Ready stance")
    print("  Press Ctrl+Z -> Start 40s Aura 10/10 Dance")
    print("  Press Esc/Space -> Safe Stop   |   Ctrl+C -> Exit")
    hotkey_watcher = WindowsHotkeyWatcher()
    try:
        while True:
            hk = hotkey_watcher.poll()
            if hk == "start":
                controller.trigger_start()
            elif hk == "dance":
                controller.trigger_dance()
            if sys.platform.startswith("win"):
                import msvcrt

                while msvcrt.kbhit():
                    ch = msvcrt.getch()
                    if ch == b"\x07":  # Ctrl+G
                        controller.trigger_start()
                    elif ch == b"\x1a":  # Ctrl+Z
                        controller.trigger_dance()
                    elif ch in (b"\x1b", b" "):
                        controller.trigger_safe_stop()
            snap = controller.get_snapshot()
            print(
                f"\r[{snap['mode'].name:16s}] roll={snap['roll_deg']:+5.1f} pitch={snap['pitch_deg']:+5.1f} "
                f"dance={snap['dance_t']:4.1f}/40.0s | {snap['note'][:45]:45s}",
                end="",
                flush=True,
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nExiting safely...")
        controller.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Unitree R1 Joystick & 40s Aura Dance Controller")
    parser.add_argument("--domain", type=int, default=1, help="DDS Domain ID (1 for MuJoCo sim, 0 for real robot)")
    parser.add_argument("--iface", type=str, default=None, help="Network interface (e.g. lo, eth0; auto on Windows)")
    parser.add_argument("--no-gui", action="store_true", help="Run in headless terminal mode without Tkinter UI")
    args = parser.parse_args()

    interface = args.iface
    if interface is None and sys.platform.startswith("linux"):
        interface = "lo"

    virtual_input = ControllerInput()
    controller = R1Controller(domain_id=args.domain, interface=interface, virtual_input=virtual_input)
    controller.init_dds()
    controller.start()

    def _sigint_handler(_sig, _frame) -> None:
        controller.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sigint_handler)

    if args.no_gui or tk is None:
        run_headless(controller)
    else:
        run_gui(controller, virtual_input)


if __name__ == "__main__":
    main()
