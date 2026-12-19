"""Planar MuJoCo model, upright balance, and recovery from either direction."""

from math import asin, atan2, cos, degrees, hypot, radians, sin

import mujoco as mj
import numpy as np
from scipy.linalg import solve_continuous_are

# SI units in MuJoCo. The single leg represents both sides of the robot.
LEG_LENGTH = 0.50
RW, RL = 0.10, 0.02  # Wheel and leg link radii
MU = 0.80
LIMIT = (90.0, 90.0, 32.0)  # Hip, knee and wheel torque caps in N m
DT = 0.001  # One step per millisecond
Q = np.diag([90000.0, 220000.0, 220000.0, 4000.0, 800.0, 300.0, 300.0])
R = np.diag([1.0, 1.0, 10.0])


class Design:
    def __init__(self, length_mm, height_mm, ratio, hip_x_mm, hip_z_mm):
        self.length_mm = length_mm
        self.height_mm = height_mm
        self.ratio = ratio
        self.hip_x_mm = hip_x_mm
        self.hip_z_mm = hip_z_mm

        # Convert the five design inputs to model dimensions in meters.
        self.thigh = LEG_LENGTH * self.ratio
        self.shank = LEG_LENGTH * (1 - self.ratio)
        self.hip_x = self.hip_x_mm / 1000
        self.hip_z = self.hip_z_mm / 1000
        self.half_length = self.length_mm / 2000
        self.half_height = self.height_mm / 2000
        self.thigh_I = self.thigh**2 / 12 + 0.0001
        self.shank_I = self.shank**2 / 12 + 0.0001
        self.body_I = 14 * (self.half_length**2 + self.half_height**2) / 3

    def lowest(self, pitch, hip, knee):
        """Lowest point relative to the chassis center at the start of a fall."""
        joint = self.hip_z * cos(pitch) - self.hip_x * sin(pitch)
        elbow = joint - self.thigh * cos(pitch + hip)
        hub = elbow - self.shank * cos(pitch + hip + knee)
        body = -self.half_length * abs(sin(pitch)) - self.half_height * abs(cos(pitch))
        return min(body, min(joint, elbow, hub) - RL, hub - RW)


def xml(d):
    """Build the MuJoCo model from the five dimensions."""
    W, H, A, B = d.half_length, d.half_height, d.thigh, d.shank
    HX, HZ = d.hip_x, d.hip_z
    shape = f'<geom name="envelope" type="box" size="{W} .055 {H}"/>'
    ix = 14 * (H**2 + .055**2) / 3
    iz = 14 * (W**2 + .055**2) / 3
    actuators = ''
    joints = ['hip', 'knee', 'wheel']
    for i in range(3):
        joint = joints[i]
        cap = LIMIT[i]
        actuators += f'<motor name="{joint}_drive" joint="{joint}" '
        actuators += f'ctrllimited="true" ctrlrange="{-cap} {cap}"/>'

    return f"""<mujoco model="ME601 | Planar fall recovery">
  <compiler angle="degree" inertiafromgeom="false"/>
  <option timestep="{DT}" integrator="implicitfast" cone="elliptic" gravity="0 0 -9.81"/>
  <default>
    <joint axis="0 1 0"/>
    <geom contype="1" conaffinity="2" friction="{MU} .002 .0001" solref=".006 1" rgba=".12 .26 .38 1"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 .05" rgba="1 1 1 1" contype="2" conaffinity="1"/>
    <body name="chassis">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="pitch"/>
      <inertial pos="0 0 0" mass="14" diaginertia="{ix} {d.body_I} {iz}"/>
      {shape}
      <body name="thigh" pos="{HX} 0 {HZ}">
        <joint name="hip" limited="true" range="-150 150" damping=".45" armature=".015"/>
        <inertial pos="0 0 {-A/2}" mass="2" diaginertia="{2*d.thigh_I} {2*d.thigh_I} .0004"/>
        <geom name="upper" type="capsule" fromto="0 -.09 0 0 -.09 {-A}" size="{RL}" rgba=".94 .46 .09 1"/>
        <body name="shank" pos="0 0 {-A}">
          <joint name="knee" limited="true" range="-155 5" damping=".45" armature=".015"/>
          <inertial pos="0 0 {-B/2}" mass="2" diaginertia="{2*d.shank_I} {2*d.shank_I} .0004"/>
          <geom name="lower" type="capsule" fromto="0 -.13 0 0 -.13 {-B}" size="{RL}" rgba=".06 .68 .63 1"/>
          <body name="tire" pos="0 0 {-B}">
            <joint name="wheel" armature=".001"/>
            <inertial pos="0 0 0" mass="2" diaginertia="{.55*RW**2} {RW**2} {.55*RW**2}"/>
            <geom name="tread" type="cylinder" pos="0 -.18 0" euler="90 0 0" size="{RW} .025" rgba=".045 .065 .09 1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>{actuators}</actuator>
</mujoco>"""


def balance_targets(design):
    """Place the center of mass over the wheel and compute the holding torques."""
    offset = design.hip_x
    knee = radians(-62)
    a = 15 * design.thigh + 17 * design.shank * cos(knee)
    b = 17 * design.shank * sin(knee)
    hip = asin(14 * offset / hypot(a, b)) - atan2(b, a)
    angles = np.array([0.0, hip, knee])
    hold = np.array([-9.81 * 14 * offset, -9.81 * 17 * design.shank * sin(hip + knee), 0.0])
    height = RW - design.hip_z + design.thigh * cos(hip) + design.shank * cos(hip + knee)
    return angles, hold, height


def rolling_matrix(model, data):
    # Map body speed and three angular rates to all six velocities.
    hub = model.body('tire').id
    J = np.empty((3, 6))
    mj.mj_jacBody(model, data, J, None, hub)
    T = np.zeros((6, 4))
    T[0, 0] = 1
    T[2, 1] = 1
    T[3, 2] = 1
    T[4, 3] = 1

    # No vertical hub motion and no sliding at the tire.
    T[1] = -J[2] @ T
    wheel_rate = J[0] @ T / RW
    T[5] = wheel_rate - np.sum(T[2:5], axis=0)
    return T


def reduced_force(model, data, angles, hold):
    data.qpos[2:5] = angles
    mj.mj_forward(model, data)
    T = rolling_matrix(model, data)
    motor_force = T[3:].T @ hold
    bias = T.T @ data.qfrc_bias
    return motor_force - bias


def linearize(model, design, angles, hold):
    """Linearize near upright balance with rolling and no slip."""
    d = mj.MjData(model)
    hub = model.body('tire').id
    d.qpos[2:5] = angles
    mj.mj_forward(model, d)
    d.qpos[1] += RW - d.xpos[hub, 2]
    mj.mj_forward(model, d)

    knee = model.body('shank').id
    if d.qpos[1] <= design.half_height or d.xpos[knee, 2] <= RL:
        raise ValueError('No tire-only equilibrium: check ground clearance')

    M = np.empty((6, 6))
    mj.mj_fullM(model, d, M)
    T = rolling_matrix(model, d)
    Mr = T.T @ M @ T
    residual = reduced_force(model, d, angles, hold)
    if np.linalg.norm(residual) > 1e-7:
        raise ValueError('Static equilibrium residual too large')

    # Central differences for the three angles. Velocity products vanish at rest.
    eps = 1e-5
    stiffness = np.zeros((4, 3))
    for i in range(3):
        delta = np.zeros(3)
        delta[i] = eps
        plus = reduced_force(model, d, angles + delta, hold)
        minus = reduced_force(model, d, angles - delta, hold)
        stiffness[:, i] = (plus - minus) / (2 * eps)

    damped = T.copy()
    for i in range(6):
        damped[i] = model.dof_damping[i] * T[i]
    damping = T.T @ damped

    # State: pitch, hip, knee, horizontal speed and three angular rates.
    A = np.zeros((7, 7))
    A[:3, 4:] = np.eye(3)
    A[3:] = np.linalg.solve(Mr, np.column_stack([stiffness, -damping]))
    B = np.zeros((7, 3))
    B[3:] = np.linalg.solve(Mr, T[3:].T)
    return A, B


def curve(t, knots, values):
    """Cubic interpolation with zero slope at each target."""
    u = np.interp(t, knots, np.arange(len(knots)))
    i = np.minimum(u.astype(int), len(knots) - 2)
    a = u - i
    w = a * a * (3 - 2 * a)
    v = np.asarray(values)
    return v[i] + w * (v[i + 1] - v[i])


def path(knots, hip, knee, wheel_knots, torque):
    t = np.arange(int(np.ceil(knots[-1])) + 1)
    hip_targets = np.radians(curve(t, knots, hip))
    knee_targets = np.radians(curve(t, knots, knee))
    wheel_targets = curve(t, wheel_knots, torque)
    return np.column_stack((hip_targets, knee_targets, wheel_targets))


def references(d, hip_eq):
    """Hip and knee targets in degrees, time in ms, wheel torque in N m."""
    L = (d.length_mm - 400) / 100
    H = (d.height_mm - 250) / 70
    r = (d.ratio - .5) / .15
    x = d.hip_x_mm / 50
    z = (d.hip_z_mm + 30) / 60

    # Forward fall: fold, swing, extend. Allow LQR from mid-extension.
    swing_ms = 210 + 35 * r + 20 * x
    half_extension = 150 - 27 * z
    push = 510 + swing_ms
    gate = push + half_extension
    times = [0, 170, 340, 510, push, gate, gate + half_extension]
    hip = [45, 52, 90, 18, -84 - 7 * z + 2 * H, 50, hip_eq]
    knee = [-90, -132, -152, -155, -127, -92 - 4 * L, -62]
    front = path(times, hip, knee, times, [0, 8, 0, 8, 26, -32, 0])

    # Backward fall: roll into the forward starting posture.
    reach = 340 + 15 * L + 10 * H
    tuck = reach + 300 + 15 * r
    times = [0, reach, tuck, tuck + 540]
    back = path(
        times, [45, 125 + 4 * x - 3 * z, -12, 45], [-90, 0, -90, -90],
        [0, reach, tuck, tuck + 270, tuck + 540], [0, 0, -10, 10, 0],
    )
    return front, back, gate


def wheel_contact(data, tire):
    for contact in data.contact:
        if tire in contact.geom:
            return True
    return False


def wheel_only(data, tire):
    if data.ncon == 0:
        return False
    for contact in data.contact:
        if tire not in contact.geom:
            return False
    return True


def ready_for_forward(pitch, q, v):
    # Match the starting angles before beginning the forward movement.
    if abs(pitch - radians(90)) >= radians(3):
        return False
    if abs(q[3] - radians(45)) >= radians(3):
        return False
    if abs(q[4] - radians(-90)) >= radians(3):
        return False

    speed_limits = [0.05, 0.05, 0.1, 0.1, 0.1, 0.5]
    for i in range(6):
        if abs(v[i]) >= speed_limits[i]:
            return False
    return True


def is_stable(q, v, target_height):
    # Near the equilibrium height, upright, and moving slowly.
    pitch = atan2(sin(q[2]), cos(q[2]))
    height_ok = abs(q[1] - target_height) < 0.020
    pitch_ok = abs(pitch) < radians(5)
    speed_ok = abs(v[0]) < 0.2
    rotation_ok = abs(v[2]) < 0.2
    return height_ok and pitch_ok and speed_ok and rotation_ok


class Robot:
    """Compute each design's model, LQR gain and motion targets once."""

    def __init__(self, design):
        self.design = design
        self.model = mj.MjModel.from_xml_string(xml(design))
        self.angles, self.hold, self.height = balance_targets(design)
        A, B = linearize(self.model, design, self.angles, self.hold)
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)
        if not np.all(np.linalg.eigvals(A - B @ self.K).real < 0):
            raise ValueError('Unstable balance controller')
        self.front, self.back, self.gate = references(design, degrees(self.angles[1]))

    def simulate(self, angle, alpha, record=False):
        """Run one fall from rest. Return a 0/1 result and optional trajectory."""
        if not 0 < alpha <= 1:
            raise ValueError('Torque fraction must be in (0, 1]')
        caps = alpha * np.array(LIMIT)
        model = self.model
        front, back = self.front, self.back
        tire = model.geom('tread').id
        chassis = model.body('chassis').id
        d = mj.MjData(model)
        q, v = d.qpos, d.qvel
        p = radians(angle)
        h = radians(45)
        k = radians(-90)
        q[:] = [0, .001 - self.design.lowest(p, h, k), p, h, k, 0]
        mj.mj_forward(model, d)

        rolling = angle < 0
        balancing = False
        start, end = 1400, 5000  # 1 ms per step, including 1.4 s settling
        quiet = 0
        stable = 0
        step = 0
        success = False
        trace = []
        while step < end:
            pitch = atan2(sin(q[2]), cos(q[2]))
            tire_down = wheel_contact(d, tire)
            t = step - start

            # 1. Roll forward and settle without resetting the state.
            if rolling and t >= len(back) - 1:
                body_down = False
                for contact in d.contact:
                    if chassis in model.geom_bodyid[contact.geom]:
                        body_down = True
                if body_down and ready_for_forward(pitch, q, v):
                    quiet += 1
                else:
                    quiet = 0

                if quiet >= 100 and t >= len(back) - 1 + 1400:
                    rolling = False
                    start = step
                    end = step + 4600
                    t = 0

            # 2. Switch to LQR during the second half of leg extension.
            if not rolling and t >= self.gate:
                if q[1] > 0.40 and abs(pitch) <= radians(40):
                    balancing = True

            if balancing:
                angle_error = np.array([pitch, q[3], q[4]]) - self.angles
                rates = [v[0], v[2], v[3], v[4]]
                error = np.concatenate((angle_error, rates))
                u = self.hold - self.K @ error
            else:
                if rolling:
                    ref = back
                else:
                    ref = front

                index = max(0, min(t, len(ref) - 1))
                hip, knee, wheel = ref[index]
                if t < 0 or t >= len(ref) - 1:
                    wheel = 0.0

                # PD control of the hip and knee.
                hip_torque = 540 * (hip - q[3]) - 32 * v[3]
                knee_torque = 540 * (knee - q[4]) - 32 * v[4]
                u = [hip_torque, knee_torque, wheel]

            # 3. Limit wheel speed and apply the three torque caps.
            if not tire_down:
                u[2] = -0.15 * v[5]
            upper = 2 * (30 - v[5])
            lower = -2 * (30 + v[5])
            u[2] = min(upper, max(lower, u[2]))
            for i in range(3):
                d.ctrl[i] = max(-caps[i], min(caps[i], u[i]))

            if record and step % 40 == 0:
                trace.append([step / 1000] + q.tolist())
            mj.mj_step(model, d)
            step += 1

            # 4. Require 1,000 consecutive stable steps (one second).
            if not rolling and wheel_only(d, tire) and is_stable(q, v, self.height):
                stable += 1
            else:
                stable = 0

            if stable >= 1000:
                success = True
                if not record:
                    break

            # Stop early if less than one second of balance is possible.
            remaining = end - step
            if not record and not rolling and stable + remaining < 1000:
                break

        return int(success), trace
