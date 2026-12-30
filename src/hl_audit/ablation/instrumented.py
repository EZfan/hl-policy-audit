"""Instrumented HL v2 policies with per-block ablation gates.

When no blocks are disabled, delegates to envpool originals (bitwise equivalence).
When blocks are disabled, recomputes with neutralized sections.
"""

from __future__ import annotations

import numpy as np
from envpool.mujoco.gym import heuristic as _hl

from hl_audit.ablation.gate import (
    ANT_BLOCKS,
    AblationGate,
    HALFCHEETAH_BLOCKS,
    WALKER2D_BLOCKS,
)


class InstrumentedAnt:
    def __init__(self, gate: AblationGate | None = None) -> None:
        self.gate = gate or AblationGate()
        self._ref = _hl.Ant()

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        if not self.gate.disabled:
            return self._ref(obs, step)
        g = self.gate
        height, w, x, y, z = obs[:, :5].T
        h1, k1, h2, k2, h3, k3, h4, k4 = obs[:, 5:13].T
        vx, vy, vz, wx, wy, wz = obs[:, 13:19].T
        dh1, dk1, dh2, dk2, dh3, dk3, dh4, dk4 = obs[:, 19:27].T
        n = obs.shape[0]
        if g.on("orientation"):
            along = 1 - 2 * (z * z + y * y)
            across = 2 * (w * z + x * y)
            yaw = np.arctan2(across - along, along + across)
            roll, pitch = 2 * (w * x + y * z), 2 * (w * y - x * z)
            dr, dp = (wx - wy) / np.sqrt(2), (wx + wy) / np.sqrt(2)
            bank = (roll - pitch) / np.sqrt(2) + 0.037 * dr
            lean = (roll + pitch) / np.sqrt(2) + 0.037 * dp
        else:
            yaw = bank = lean = dr = dp = np.zeros(n)

        level = height + 0.025 * vz - 0.08
        if g.on("foot_clearance"):
            left = level + bank + h1 * lean - 0.566 * np.sin(k1 + 0.025 * dk1)
            right = level - bank - h3 * lean + 0.566 * np.sin(k3 + 0.025 * dk3)
            left = np.clip(1 - 6 * left, 0, 1)
            right = np.clip(1 - 6 * right, 0, 1)
            load, skew = (left + right) / 2, (left - right) / 2
            front = np.clip(1 - 5 * (level - lean + h4 * bank - 0.566 * np.sin(k4)), 0, 1)
            back = np.clip(1 - 5 * (level + lean - h2 * bank + 0.566 * np.sin(k2)), 0, 1)
            offset = height - 0.55
            dip = np.clip(0.5 - 5 * offset - 0.10 * vz, 0, 1)
        else:
            load = np.ones(n)
            skew = front = back = dip = offset = np.zeros(n)
        rise = np.maximum(0, vz)
        slow = 7 - vx
        stride = h1 - h3
        sweep = dh1 - dh3
        extend = dk1 - dk3
        steer = h1 + h3
        flex = k1 - k3 - 1.05
        reach = k1 + k3
        pivot = dh1 + dh3
        ankle_rate = dk1 + dk3
        fore = k4 - 0.52
        aft = k2 + 0.52
        if g.on("stride_state"):
            retract = np.clip(0.3 + 2 * (stride + 0.0252 * sweep), 0, 1)
            swing = np.clip(0.5 + 0.0765 * sweep - 0.408 * stride, 0, 1)
            nose_down = np.clip(0.12 + 6.4 * lean, 0, 1)
            jump = np.maximum(0, height + 0.051 * rise**2 - 0.65)
            crouch = np.clip(1 - 10 * (height - 0.43) - 0.32 * vz, 0, 1)
            arc = np.clip(0.8 * (stride - 0.0495 * sweep), -1, 1)
            course = yaw + 0.1 * wz
            drift = vy - 2 * course
        else:
            retract = swing = nose_down = jump = crouch = arc = np.zeros(n)
            course = drift = np.zeros(n)

        if g.on("driving_thrust"):
            push = -1.01 + 0.8774 * lean + 0.09961 * dp + 0.8242 * flex
            push -= 0.07113 * sweep + 0.9463 * aft - 0.03889 * dk4
            push -= 1.679 * np.abs(bank) - 0.7082 * rise - 0.2524 * retract
            push += 0.6136 * swing - stride * (0.1635 - 1.034 * lean)
            push += load * (0.7034 - 0.121 * slow - 0.4514 * stride)
            push += dip * (0.4189 - 0.7609 * vz + 0.06157 * sweep)
            push += 7.468 * bank * skew - crouch * (0.6799 * stride - 2.847 * flex)
            push -= 0.1662 * stride * arc + 0.2 * stride * front
            lift = -0.04662 * slow + 0.01117 * sweep - 0.04093 * extend
            lift -= 0.2185 * rise + 0.1545 * retract
            lift -= load * (
                0.3919 - 0.06571 * slow + 0.406 * stride + 0.09716 * extend + 1.335 * np.abs(bank)
            )
            lift -= 0.4891 * lean * stride - 0.5779 * swing * dip
            lift += arc * (0.2834 + 0.05977 * stride)
        else:
            push = lift = np.zeros(n)

        if g.on("yaw_turn"):
            turn = -0.3713 * steer - 0.02787 * pivot
            turn += dip * (0.4097 * yaw - 0.958 * steer) - 0.05073 * yaw * slow
            turn += 0.7286 * yaw * stride + 1.574 * bank * load
            turn += 1.19 * bank * retract + arc * (0.3915 * bank - 0.5252 * course)
            turn -= 0.05839 * drift * front
        else:
            turn = np.zeros(n)

        if g.on("roll_balance"):
            balance = 0.2644 * yaw - 1.22 * reach - 0.0712 * ankle_rate
            balance -= 0.4619 * yaw * dip + back * (0.2418 * h2 + 0.04558 * drift)
            balance += 0.06006 * stride * skew + 0.7586 * bank * retract
            balance -= 0.03498 * drift * arc
        else:
            balance = np.zeros(n)

        if g.on("fore_brace"):
            front_hip = 1.182 * yaw - 1.294 * bank + 0.2358 * wz + 0.2746 * steer
            front_hip -= 0.4121 * h4 - 0.2886 * h2 - 0.02065 * pivot
            front_hip -= 0.08409 * dh4 - 0.03761 * dh2
            front_hip += skew * (0.4554 - 0.279 * stride + 0.05837 * sweep - 0.1711 * extend)
            front_hip -= dip * (0.8692 * yaw + 0.2389 * vy + 0.2251 * wz)
            front_hip += front * (1.771 * bank - 0.04007 * drift)
            front_hip -= 1.724 * bank * stride + 1.915 * bank * nose_down
            front_hip += 2.99 * bank * load + 0.4409 * drift * crouch
            front_toe = 0.1828 + 0.04512 * slow + 1.845 * offset + 0.1953 * vz
            front_toe -= 1.801 * fore + 0.1719 * dk4 + 0.9478 * np.abs(bank)
            front_toe -= 0.4152 * rise + 1.224 * jump
            front_toe += dip * (0.204 * stride + 0.8782 * lean + 0.2183 * vz)
            front_toe += load * (0.448 * stride + 1.969 * lean)
            front_toe -= 7.099 * bank * skew
            front_toe += back * (0.1584 * stride + 0.8605 * lean)
            front_toe -= 1.951 * lean * front
        else:
            front_hip = front_toe = np.zeros(n)

        if g.on("aft_brace"):
            back_hip = 0.6869 * yaw + 0.1477 * wz - 0.2927 * h2 + 0.01457 * pivot
            back_hip += 0.02082 * dh4 - 0.07578 * dh2 - 1.375 * bank * back
            back_hip -= 0.06807 * yaw * slow + 0.02599 * sweep * skew
            back_hip -= crouch * (0.1392 * drift + 0.5772 * reach + 1.991 * bank)
            back_hip += 1.267 * bank * arc
            back_toe = 0.04311 * slow - 1.689 * offset + 0.2104 * stride
            back_toe -= 0.5568 * flex + 0.331 * fore + 1.711 * aft + 0.1763 * dk2
            back_toe -= 0.839 * np.abs(bank) - 0.05967 * retract
            back_toe -= dip * (1.209 * lean + 0.1529 * vz + 0.05704 * slow + 0.316 * swing)
            back_toe += swing * (0.4023 + 1.102 * lean) + 0.04694 * extend * load
            back_toe += 0.07905 * stride * nose_down - 1.686 * lean * crouch
            back_toe -= 0.1155 * stride * arc
            back_toe -= back * (0.1851 * stride + 1.522 * lean)
            back_toe += 0.6008 * lean * front
        else:
            back_hip = back_toe = np.zeros(n)

        torque = np.column_stack((
            front_hip, front_toe, turn + push, balance + lift,
            back_hip, back_toe, turn - push, balance - lift,
        ))
        action = np.tanh(torque)
        if g.on("landing_cap"):
            compression = np.maximum(0, 0.43 - height - 0.022 * vz)
            cap = np.clip(0.72 + 0.034 * vx - 2 * compression, 0.48, 1)
            drive = [2, 3, 6, 7]
            action[:, drive] = np.clip(action[:, drive], -cap[:, None], cap[:, None])
        return action


class InstrumentedHalfCheetah:
    def __init__(self, gate: AblationGate | None = None) -> None:
        self.gate = gate or AblationGate()
        self._ref = _hl.HalfCheetah()

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        if not self.gate.disabled:
            return self._ref(obs, step)
        g = self.gate
        z, pitch, rh, rk, rf, fh, fk, _ = obs[:, :8].T
        vx, vz, omega, drh, drk, drf, dfh, dfk, dff = obs[:, 8:].T
        n = len(obs)
        if g.on("pitch_height"):
            pitch = pitch - 2 * np.pi * np.rint(pitch / (2 * np.pi))
            spin = omega + 0.074 * (drh + dfh) + 0.043 * (drk + dfk)
            lean = pitch + 0.03 * spin
            height = z + 0.08 + 0.0288 * vz
        else:
            spin = omega
            lean = pitch
            height = z + 0.08
        if g.on("compression_load"):
            rear = np.maximum(0, -height - 0.516 * lean)
            front = np.maximum(0, -height + 0.516 * lean)
        else:
            rear = front = np.zeros(n)
        slow = 15 - vx
        fast = np.clip((vx - 7) / 9, 0, 1)
        u = np.empty((6, n))
        phase = step % 6 if g.on("gait_phase") else 0
        if phase == 0:
            u[0] = 3.235 - 0.09454 * drk
            u[1] = 1.731
            u[2] = 0.156 * slow - 8.776 * height - 1.809 * vz - 0.08855 * dfh
            u[3] = -2.216 + 0.2147 * slow - 0.5394 * spin - 2.037 * fh
            u[3] += 1.228 * fk + 1.82 * fast
            u[4] = -2.601 + 1.741 * fk - 0.1622 * dfk
            u[5] = -0.6791 - 0.4969 * spin
        elif phase == 1:
            u[0] = 1.283 + 14.69 * lean + 3.644 * rh - 0.03625 * drk + 0.141 * dfh
            u[1] = -1.523 + 18.9 * height + 15.72 * lean + 1.442 * vz + 4.697 * rh
            u[2] = -7.678 * lean - 1.289 * vz + 2.953 * rh + 1.917 * fk + 0.07172 * drk - 14.46 * rear
            u[3] = 0.06444 * slow - 0.04291 * dfh + 0.5417 * fast
            u[4] = -0.0371 * slow + 15.92 * height + 5.35 * lean + 2.514 * rh
            u[4] -= 0.008464 * drf + 0.08238 * dfh + 0.1204 * dfk + 0.07659 * dff + 15.47 * front + 1.474 * fast
            u[5] = -0.2247 * slow - 0.5563 * vz - 0.05852 * dfh - 0.1526 * dff - 20.72 * front
        elif phase == 2:
            u[0] = -3.189 + 9.55 * height + 0.8561 * fast
            u[1] = -9.662 * height - 1.206 * vz + 1.308 * rh - 0.09982 * drh - 0.07033 * drk
            u[2] = -17 * height - 2.641 * spin - 0.2209 * drh
            u[3] = 0.1695 * slow - 19.55 * height - 2.222 * rk - 3.643 * fh - 0.1346 * dfh - 3.281 * fast
            u[4] = 1.565 + 9.01 * height - 0.1015 * dff
            u[5] = -0.08846 * slow + 1.071 * fh + 0.2262 * fk + 0.05974 * drh + 0.06801 * drf
        elif phase == 3:
            u[0] = -0.2133 * slow + 5.325 * lean - 0.09568 * dfh - 0.06141 * dfk
            u[1] = 0.09606 * slow - 18.7 * height - 0.5151 * spin - 0.1266 * drk - 0.03823 * dff
            u[2] = -2.295 + 0.6633 * vz + 0.338 * spin - 0.06714 * dfh + 14.23 * rear
            u[3] = 2.835 - 0.1481 * slow - 9.835 * height + 4.936 * lean - 0.1711 * dfh + 0.03095 * dfk
            u[4] = 1.111 - 0.05404 * slow + 20.81 * height - 11.49 * lean + 0.5741 * spin - 0.08108 * dfk + 32.58 * rear + 20.66 * front
            u[5] = 7.96 * lean + 0.412 * spin + 0.04751 * drh + 0.09868 * dfh + 16.62 * rear - 10.7 * front - 2.956 * fast
        elif phase == 4:
            u[0] = 2.064 + 9.349 * height - 0.4639 * vz
            u[1] = -2.806 + 0.3058 * slow - 18.72 * height + 1.07 * vz - 0.5021 * spin - 0.08624 * dfh + 8.45 * front - 3.579 * fast
            u[2] = -0.1839 * slow + 28.52 * height + 0.4866 * vz + 0.4052 * spin + 1.372 * fh - 0.1937 * drh + 17.07 * rear
            u[3] = 1.142 - 37.01 * height + 17.15 * lean - 5.932 * fh - 0.5855 * fk - 4.124 * rear
            u[4] = -0.123 * slow - 0.1491 * dfk + 6.299 * rear
            u[5] = 0.06974 - 0.02544 * dfk + 11.7 * rear - 10.58 * front
        else:
            u[0] = 5.484 + 17.47 * lean - 0.8835 * vz + 2.907 * rk - 2.188 * rf
            u[0] -= 0.1691 * drh + 0.1445 * drk - 9.288 * rear
            u[1] = -16.05 * height - 6.144 * lean - 1.885 * rk - 1.658 * fh - 0.01697 * drh + 0.09005 * drk - 2.342 * fast
            u[2] = 0.0915 * slow + 24.72 * height + 5.791 * lean - 1.755 * vz - 3.1 * rf
            u[3] = -13.29 * height + 6.436 * lean - 2.809 * fh
            u[4] = -5.084 + 0.1945 * slow + 19.5 * height - 4.108 * lean + 0.6037 * vz - 0.5706 * spin - 0.109 * dfk
            u[5] = -1.793 + 2.075 * height + 0.09102 * drh

        if g.on("speed_fast_feedback"):
            u[0] -= fast * (5.276 * lean - 1.046 * vz)
            u[1] -= 0.2205 * vz * fast
            u[2] += 1.118 * vz * fast
            u[5] += fast * (0.8901 * vz + 0.4213 * spin)
        if g.on("tilt_guard"):
            tilt = pitch + 0.05 * spin
            tip = tilt - np.clip(tilt, -0.2, 0.2)
            u[0] += 3.986 * tip
        action = np.tanh(u.T)
        if g.on("recovery_stuck"):
            stuck = (z < -0.29) & (vx < 1.8)
            if stuck.any():
                push = np.array([-1, -1, -1, 0.4, 0.7, -0.8])
                action[stuck] = push if step % 4 == 0 else -push
        if g.on("recovery_flipped"):
            flipped = np.abs(pitch) > 2.06
            if flipped.any():
                angle = step * 1.255 - 0.115 * omega[flipped, None]
                angle = angle + [-0.34, -1.61, 0.37, -1, -1, -0.62]
                action[flipped] = np.clip(5 * np.sin(angle), -1, 1)
        return action


class InstrumentedWalker2d:
    def __init__(self, gate: AblationGate | None = None) -> None:
        self.gate = gate or AblationGate()
        self._ref = _hl.Walker2d()

    def __call__(self, obs: np.ndarray, step: int) -> np.ndarray:
        if not self.gate.disabled:
            return self._ref(obs, step)
        g = self.gate
        z, pitch = obs[:, :2].T
        vx, vz, spin = obs[:, 8:11].T
        hip, knee, ankle = obs[:, 2:8].reshape(-1, 2, 3).T
        dh, dk, da = obs[:, 11:].reshape(-1, 2, 3).T
        n = len(obs)
        height = z - 1.13
        lean = pitch + 0.04 * spin
        slow = 7 - vx
        thigh = hip - pitch
        shin = thigh + knee
        reach = 0.45 * np.sin(thigh) + 0.50 * np.sin(shin)
        if g.on("foot_gap_load"):
            heel = z - 0.20 * np.cos(pitch) - 0.45 * np.cos(thigh) - 0.50 * np.cos(shin)
            gap = heel + 0.20 * np.minimum(0, np.sin(shin + ankle)) - 0.06
            load = np.clip(1 - 8 * gap, 0, 1)
        else:
            load = np.ones_like(reach)
        if g.on("stride_timing"):
            start = np.array([[1], [-1]]) * max(0, 1 - step / 25)
            lead = np.tanh(3 * (reach - reach[::-1]))
            advance = hip + 0.0375 * dh
            swing = np.tanh(2 * (advance - advance[::-1]))
        else:
            start = lead = swing = np.zeros((2, n))
        if g.on("hip_drive"):
            drive = -2.989 * hip - 1.903 * knee - 0.103 * dk
            drive += 1.858 * knee[::-1] + 0.08134 * dk[::-1] - 0.02659 * da[::-1]
            drive -= 3.375 * reach[::-1]
        else:
            drive = np.zeros((2, n))
        if g.on("pitch_coupling"):
            drive -= 0.9855 + 1.798 * pitch - 0.094 * slow + 0.1444 * spin
            drive += load * (1.104 + 0.1501 * dk - 1.854 * lean + 1.015 * vz)
            drive += load[::-1] * (1.782 * lean - 0.2242 * slow)
            drive += lead * (2.946 * lean - 2.43 * height - 0.1287 * vz + 1.06 * knee + 1.73 * ankle)
            drive += swing * (0.7989 + 0.9646 * knee - 1.047 * ankle)
        if g.on("knee_bend"):
            bend = 1.277 * hip - 1.896 * knee + 1.035 * ankle - 0.2236 * dk
            bend -= 0.03687 * da
            bend -= 0.7231 * knee[::-1] + 0.3914 * ankle[::-1] - 0.2525 * dh[::-1]
            bend -= 4.462 * pitch - 0.2117 * slow + 0.2027 * vz + 0.1621 * spin
            bend -= 1.74 * start
            bend -= load * (0.7559 + 1.422 * thigh - 0.3005 * ankle - 13.52 * height - 1.124 * lean - 0.8521 * vz)
            bend -= load[::-1] * (1.025 - 1.399 * lean)
            bend += lead * (1.698 * lean - 13.34 * height - 1.216 * vz - 0.4182 * slow + 0.9865 * knee + 1.061 * ankle)
            bend -= swing * (0.6197 + 0.3054 * ankle)
        else:
            bend = np.zeros((2, n))
        if g.on("ankle_toe"):
            toe = 0.6828 * knee + 0.06861 * dk - 0.07498 * da
            toe += 0.1718 * hip[::-1] + 1.827 * knee[::-1] - 0.01278 * dk[::-1]
            toe += 0.09559 * spin + 0.9042 * start
            toe -= load * (0.2436 - 1.289 * ankle - 6.285 * height + 2.014 * lean - 0.6747 * vz - 0.3592 * slow)
            toe -= 0.1721 * slow * load[::-1]
            toe -= lead * (1.104 - 1.02 * lean + 1.793 * height + 0.2928 * vz + 0.6044 * knee - 2.788 * ankle)
            toe += swing * (0.8552 - 1.055 * knee - 1.956 * ankle)
        else:
            toe = np.zeros((2, n))
        return np.tanh(np.stack((drive, bend, toe)).T.reshape(-1, 6))


INSTRUMENTED = {
    "Ant-v5": (InstrumentedAnt, ANT_BLOCKS),
    "HalfCheetah-v5": (InstrumentedHalfCheetah, HALFCHEETAH_BLOCKS),
    "Walker2d-v5": (InstrumentedWalker2d, WALKER2D_BLOCKS),
}

CORE_BLOCKS: dict[str, frozenset[str]] = {
    "Ant-v5": frozenset({"fore_brace", "aft_brace", "roll_balance", "yaw_turn", "landing_cap", "stride_state"}),
    "HalfCheetah-v5": frozenset({"recovery_stuck", "recovery_flipped", "tilt_guard", "speed_fast_feedback", "compression_load"}),
    "Walker2d-v5": frozenset({"stride_timing", "ankle_toe", "knee_bend", "pitch_coupling"}),
}