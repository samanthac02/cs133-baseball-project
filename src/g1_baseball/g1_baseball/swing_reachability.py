import ast
import inspect
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException
from ament_index_python.packages import get_package_share_directory
from baseball_interfaces.msg import Pitch
from . import twohand_trajectory
from .KinematicChain import KinematicChain, JointType, parse_HTML
from utils.TransformHelpers import ep, eR, R_from_quat
from utils.TrajectoryUtils import spline5, goto5


def swing_constants():
    tree = ast.parse(inspect.getsource(twohand_trajectory.TrajectoryNode))
    init = next(item for item in tree.body[0].body
                if isinstance(item, ast.FunctionDef) and item.name == '__init__')
    assignments = {ast.unparse(target): statement.value
                   for statement in init.body if isinstance(statement, ast.Assign)
                   for target in statement.targets}
    scalars = ('contact_distance', 'grip_spacing', 'Tready',
               'lam', 'gamma', 'dt', 'contact_position_tolerance',
               'contact_velocity_tolerance', 'grip_position_tolerance')
    values = {name: ast.literal_eval(assignments['self.' + name]) for name in scalars}
    values['vcontact'] = np.array(ast.literal_eval(assignments['self.vcontact'].args[0]))
    values['qa_ready'] = np.radians(ast.literal_eval(
        assignments['self.qready[self.activeindex]'].args[0].args[0]))
    values['grip_orientation_tolerance'] = np.radians(ast.literal_eval(
        assignments['self.grip_orientation_tolerance'].args[0]))
    return values


def chain_from_urdf(node, urdf, tip):
    chain = KinematicChain.__new__(KinematicChain)
    chain.node = node
    chain.chain = parse_HTML(node, urdf, 'pelvis', tip)
    active = [step for step in chain.chain if step.type != JointType.FIXED]
    for index, step in enumerate(active):
        step.dof = index
    chain.dofs = len(active)
    return chain, [step.name for step in active]


class SwingModel:
    both_fkin = twohand_trajectory.TrajectoryNode.both_fkin
    solve_ik = twohand_trajectory.TrajectoryNode.solve_ik
    skew = twohand_trajectory.TrajectoryNode.skew

    def __init__(self, node, urdf):
        self.__dict__.update(swing_constants())
        joints = [j for j in ET.fromstring(urdf).findall('joint')
                  if j.get('type') in ('revolute', 'continuous', 'prismatic')]
        names = [j.get('name') for j in joints]
        self.rightchain, right = chain_from_urdf(node, urdf, 'bat_tip')
        self.leftchain, left = chain_from_urdf(node, urdf, 'left_grip')
        right_reach = sum(np.linalg.norm(step.Tshift[:3, 3]) for step in self.rightchain.chain) + self.contact_distance
        left_reach = sum(np.linalg.norm(step.Tshift[:3, 3]) for step in self.leftchain.chain) + self.contact_distance + self.grip_spacing
        self.reach_radius = min(right_reach, left_reach) + self.contact_position_tolerance
        right = right[:-1]
        active = list(dict.fromkeys(right + left))
        self.joint_names = active
        self.integration_step = self.dt
        self.activeindex = np.array([names.index(name) for name in active])
        self.rightcolumns = np.array([active.index(name) for name in right])
        self.leftcolumns = np.array([active.index(name) for name in left])
        self.qmin = np.full(len(names), -np.inf)
        self.qmax = np.full(len(names), np.inf)
        self.qspeed = np.full(len(names), np.inf)
        for i, joint in enumerate(joints):
            limit = joint.find('limit')
            if limit is not None:
                if joint.get('type') != 'continuous':
                    self.qmin[i], self.qmax[i] = float(limit.get('lower')), float(limit.get('upper'))
                if limit.get('velocity'):
                    self.qspeed[i] = float(limit.get('velocity'))
        self.left_offset = np.array([0., 0., -self.contact_distance - self.grip_spacing])
        self.pstart, Rstart, _, _, RL, _ = self.both_fkin(self.qa_ready)
        self.Rgrip = Rstart.T @ RL
        self.preparation_times = np.linspace(0., self.Tready, round(self.Tready / self.dt) + 1)
        preparation = [goto5(t, self.Tready, np.zeros_like(self.qa_ready), self.qa_ready)
                       for t in self.preparation_times]
        self.preparation_q, self.preparation_qdot = map(np.array, zip(*preparation))
        self.preparation_feasible = (
            np.all(self.preparation_q >= self.qmin[self.activeindex])
            and np.all(self.preparation_q <= self.qmax[self.activeindex])
            and np.all(1.875 * np.abs(self.qa_ready) / self.Tready <= self.qspeed[self.activeindex]))

    def plan(self, target, duration):
        qa = self.qa_ready.copy()
        times = np.linspace(0., duration, max(1, math.ceil(duration / self.integration_step)) + 1)
        self.dt = times[1] - times[0]
        positions, velocities = [], []
        zero = np.zeros(3)
        for t in times:
            pR, RR, JR, pL, RL, JL = self.both_fkin(qa)
            offset = RR @ self.left_offset
            grip_error = pR + offset - pL
            Rdesired = RR @ self.Rgrip
            angle = np.arccos(np.clip((np.trace(Rdesired.T @ RL) - 1.) / 2., -1., 1.))
            if (np.linalg.norm(grip_error) > self.grip_position_tolerance
                    or angle > self.grip_orientation_tolerance):
                return None
            pd, vd = spline5(t, duration, self.pstart, target, zero, self.vcontact, zero, zero)
            J = np.vstack((JR[:3], JL[:3] - JR[:3] + self.skew(offset) @ JR[3:], JL[3:] - JR[3:]))
            xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error,
                                 self.lam * eR(Rdesired, RL)))
            qdot, _ = self.solve_ik(J, xr, qa)
            positions.append(qa.copy())
            velocities.append(qdot)
            if t < duration:
                qa = np.clip(qa + self.dt * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])
        if (np.linalg.norm(pR - target) > self.contact_position_tolerance
                or np.linalg.norm(JR[:3] @ qdot - self.vcontact) > self.contact_velocity_tolerance):
            return None
        return {'times': times, 'positions': np.array(positions),
                'velocities': np.array(velocities), 'bat_axis': RR[:, 2]}


def real_roots(coefficients):
    roots = np.polynomial.Polynomial(coefficients).roots()
    real = np.abs(roots.imag) <= 1e-7 * np.maximum(1., np.abs(roots.real))
    return np.sort(roots.real[real])


def ground_time(position, velocity, acceleration, floor):
    if position[2] <= floor:
        return 0.
    roots = real_roots([position[2] - floor, velocity[2], .5 * acceleration[2]])
    return min((r for r in roots if r >= 0), default=math.inf)


def contact_windows(position, velocity, acceleration, center, radius, end):
    if end <= 0:
        return []
    d = position - center
    half_a = .5 * acceleration
    coefficients = [np.dot(d, d) - radius**2, 2 * np.dot(d, velocity),
                    np.dot(velocity, velocity) + 2 * np.dot(d, half_a),
                    2 * np.dot(velocity, half_a), np.dot(half_a, half_a)]
    roots = [r for r in real_roots(coefficients) if 0 <= r < end]
    boundaries = sorted(set([0.] + roots + [end]))
    windows = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        middle = (lo + hi) / 2 if math.isfinite(hi) else lo + max(1., abs(lo))
        if np.polynomial.polynomial.polyval(middle, coefficients) <= 0:
            windows.append((lo, hi))
    for root in roots:
        if not any(lo <= root <= hi for lo, hi in windows):
            windows.append((root, root))
    return windows


def candidate_times(windows):
    if not windows:
        return np.array([])
    starts, ends = np.asarray(windows).T
    lengths = ends - starts
    distances = np.linspace(0., lengths.sum(), 20)
    cumulative = np.r_[0., np.cumsum(lengths)]
    indices = np.minimum(np.searchsorted(cumulative[1:], distances, side='right'), len(starts) - 1)
    return starts[indices] + distances - cumulative[indices]


def orientation_score(bat_axis, ball_velocity):
    speed = np.linalg.norm(ball_velocity)
    return float(1. - np.clip(abs(bat_axis @ ball_velocity) / speed, 0., 1.)) if speed else 0.


def choose_candidate(candidates, elapsed, reaction_time):
    feasible = [candidate for candidate in candidates
                if candidate['start_delay'] >= elapsed + reaction_time]
    return max(feasible, key=lambda candidate: candidate['score'], default=None)


class SwingReachability(Node):
    def __init__(self):
        super().__init__('swing_reachability')
        share = Path(get_package_share_directory('g1_baseball'))
        defaults = {
            'urdf_file': str(share / 'urdf/g1_baseball.urdf'),
            'start_mode': 'initial', 'reaction_time': .1,
            'prediction_horizon_s': 30.,
            'swing_duration_s': 5., 'update_rate_hz': 5.,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        rate = self.value('update_rate_hz')
        self.model = SwingModel(self, Path(self.value('urdf_file')).read_text())
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, '/baseball/reachability', qos)
        self.sub = self.create_subscription(Pitch, '/baseball/pitch', self.on_pitch, qos)
        self.pitch = None
        self.timer = self.create_timer(1 / rate, self.update)
        self.get_logger().info('Ready: sampling the ball through the robot workspace; scoring 20 swings by orientation.')

    def value(self, name):
        return self.get_parameter(name).value

    def on_pitch(self, pitch):
        self.pitch = pitch
        self.candidates = None
        self.last_reason = None
        self.selected_swing = None
        self.update()

    def find_candidates(self):
        pitch = self.pitch
        position, velocity, acceleration = [
            np.array([vector.x, vector.y, vector.z])
            for vector in (pitch.release_position, pitch.initial_velocity, pitch.acceleration)
        ]
        mode = self.value('start_mode')
        self.reaction = self.value('reaction_time')
        stamp = Time.from_msg(pitch.header.stamp, clock_type=self.get_clock().clock_type)
        transform = self.buffer.lookup_transform(pitch.header.frame_id, 'pelvis', stamp).transform
        translation, q = transform.translation, transform.rotation
        translation = np.array([translation.x, translation.y, translation.z])
        quaternion = np.array([q.x, q.y, q.z, q.w])
        rotation = R_from_quat(quaternion)
        landing = ground_time(position, velocity, acceleration, pitch.ground_z + pitch.ball_diameter / 2)
        end = landing if math.isfinite(landing) else self.value('prediction_horizon_s')
        end = np.nextafter(end, 0.)
        windows = contact_windows(position, velocity, acceleration, translation,
                                  self.model.reach_radius, end)
        times = candidate_times(windows)
        self.sample_times = times
        self.expired_candidates = 0
        duration = self.value('swing_duration_s')
        preparation = self.model.Tready if mode == 'initial' else 0.
        if preparation and not self.model.preparation_feasible:
            return []
        candidates = []
        release_ns = pitch.header.stamp.sec * 10**9 + pitch.header.stamp.nanosec
        for index, arrival in enumerate(times):
            start_delay = float(arrival - duration - preparation)
            elapsed = (self.get_clock().now().nanoseconds - release_ns) / 1e9
            if start_delay < elapsed + self.reaction:
                self.expired_candidates += 1
                continue
            point = position + velocity * arrival + .5 * acceleration * arrival**2
            target = rotation.T @ (point - translation)
            plan = self.model.plan(target, duration)
            if plan is None:
                continue
            plan.update(pitch_id=pitch.pitch_id, candidate_index=index,
                        contact_time=float(arrival), contact_position=point,
                        start_delay=start_delay,
                        score=orientation_score(rotation @ plan['bat_axis'], velocity + acceleration * arrival),
                        joint_names=self.model.joint_names, start_mode=mode)
            if preparation:
                plan['times'] = np.r_[self.model.preparation_times[:-1], preparation + plan['times']]
                plan['positions'] = np.vstack((self.model.preparation_q[:-1], plan['positions']))
                plan['velocities'] = np.vstack((self.model.preparation_qdot[:-1], plan['velocities']))
            candidates.append(plan)
        self.get_logger().info(
            f'Pitch {pitch.pitch_id}: {len(candidates)}/{len(times)} candidates have a feasible swing; '
            f'{self.expired_candidates} skipped because their start time passed')
        return candidates

    def publish_result(self, reachable, start_delay, reason):
        start_stamp = None
        if reachable:
            release = self.pitch.header.stamp
            start_ns = release.sec * 10**9 + release.nanosec + round(start_delay * 1e9)
            sec, nanosec = divmod(start_ns, 10**9)
            start_stamp = {'sec': sec, 'nanosec': nanosec}
        result = {'pitch_id': self.pitch.pitch_id, 'reachable': bool(reachable),
                  'swing_start_stamp': start_stamp}
        self.pub.publish(String(data=json.dumps(result, allow_nan=False)))
        if reason != self.last_reason:
            self.get_logger().info(f'Pitch {self.pitch.pitch_id}: {reason}; swing start={start_stamp}')
            self.last_reason = reason

    def update(self):
        if self.pitch is None:
            return
        try:
            stamp = self.pitch.header.stamp
            release_ns = stamp.sec * 10**9 + stamp.nanosec
            elapsed = (self.get_clock().now().nanoseconds - release_ns) / 1e9
            if self.candidates is None:
                self.candidates = self.find_candidates()
                elapsed = (self.get_clock().now().nanoseconds - release_ns) / 1e9
            selected = choose_candidate(self.candidates, elapsed, self.reaction)
            if selected is not None:
                if self.selected_swing is not selected:
                    self.get_logger().info(
                        f"Selected candidate {selected['candidate_index'] + 1}/20; "
                        f"orientation score={selected['score']:.3f}; contact at {selected['contact_time']:.3f}s after release")
                self.selected_swing = selected
                self.publish_result(True, selected['start_delay'], 'REACHABLE')
            else:
                self.selected_swing = None
                self.publish_result(False, None, 'TOO LATE' if self.candidates or self.expired_candidates else 'OUT OF RANGE')
        except TransformException as error:
            self.publish_result(False, None, 'UNAVAILABLE: ' + str(error))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SwingReachability()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
