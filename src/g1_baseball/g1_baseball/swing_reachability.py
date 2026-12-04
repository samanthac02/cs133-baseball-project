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
from utils.TrajectoryUtils import spline5


def swing_constants():
    tree = ast.parse(inspect.getsource(twohand_trajectory.TrajectoryNode))
    init = next(item for item in tree.body[0].body
                if isinstance(item, ast.FunctionDef) and item.name == '__init__')
    assignments = {ast.unparse(target): statement.value
                   for statement in init.body if isinstance(statement, ast.Assign)
                   for target in statement.targets}
    scalars = ('contact_distance', 'grip_spacing', 'Tready', 'Tcontact', 'Tstop',
               'lam', 'gamma', 'dt')
    values = {name: ast.literal_eval(assignments['self.' + name]) for name in scalars}
    for name in ('pcontact', 'vcontact'):
        values[name] = np.array(ast.literal_eval(assignments['self.' + name].args[0]))
    values['qa_ready'] = np.radians(ast.literal_eval(
        assignments['self.qready[self.activeindex]'].args[0].args[0]))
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

    def __init__(self, node, urdf, spacing):
        self.__dict__.update(swing_constants())
        joints = [j for j in ET.fromstring(urdf).findall('joint')
                  if j.get('type') in ('revolute', 'continuous', 'prismatic')]
        names = [j.get('name') for j in joints]
        self.rightchain, right = chain_from_urdf(node, urdf, 'bat_tip')
        self.leftchain, left = chain_from_urdf(node, urdf, 'left_grip')
        right = right[:-1]
        active = list(dict.fromkeys(right + left))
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
        qa = self.qa_ready.copy()
        pstart, Rstart, _, _, RL, _ = self.both_fkin(qa)
        Rgrip = Rstart.T @ RL
        pstop = self.pcontact + .5 * self.Tstop * self.vcontact
        zero = np.zeros(3)
        samples = []
        previous = None
        for k in range(round((self.Tcontact + self.Tstop) / self.dt) + 1):
            t = k * self.dt
            pR, RR, JR, pL, RL, JL = self.both_fkin(qa)
            offset = RR @ self.left_offset
            grip_error = pR + offset - pL
            Rdesired = RR @ Rgrip
            sample = np.r_[self.Tready + t, pR]
            count = 1 if previous is None else max(1, math.ceil(np.linalg.norm(pR - previous[1:]) / spacing))
            samples.append(sample[None, :] if previous is None
                           else np.linspace(previous, sample, count + 1)[1:])
            previous = sample
            if t < self.Tcontact:
                pd, vd = spline5(t, self.Tcontact, pstart, self.pcontact, zero, self.vcontact, zero, zero)
            else:
                pd, vd = spline5(t - self.Tcontact, self.Tstop, self.pcontact, pstop, self.vcontact, zero, zero, zero)
            J = np.vstack((JR[:3], JL[:3] - JR[:3] + self.skew(offset) @ JR[3:], JL[3:] - JR[3:]))
            xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error,
                                 self.lam * eR(Rdesired, RL)))
            qdot, _ = self.solve_ik(J, xr, qa)
            qa = np.clip(qa + self.dt * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])
        samples = np.vstack(samples)
        self.times, self.positions = samples[:, 0], samples[:, 1:]
        node.get_logger().info(f'Loaded {len(samples)} swing points')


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


def classify(candidates, elapsed, reaction_time, landing_time=math.inf):
    if len(candidates) == 0:
        return False, None, 'OUT OF RANGE'
    tof, entry, exit_time = np.asarray(candidates).T
    arrival = np.maximum(entry, elapsed + reaction_time + tof)
    feasible = (arrival <= exit_time) & (arrival < landing_time) & (elapsed < landing_time)
    if feasible.any():
        index = np.argmin(np.where(feasible, arrival, np.inf))
        return True, float(arrival[index] - tof[index]), 'REACHABLE'
    return False, None, 'TOO LATE'


class SwingReachability(Node):
    def __init__(self):
        super().__init__('swing_reachability')
        share = Path(get_package_share_directory('g1_baseball'))
        defaults = {
            'urdf_file': str(share / 'urdf/g1_baseball.urdf'),
            'start_mode': 'initial', 'reaction_time': .1,
            'contact_radius': .03175, 'sample_spacing': .002, 'update_rate_hz': 5.,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        spacing, rate = self.value('sample_spacing'), self.value('update_rate_hz')
        self.model = SwingModel(self, Path(self.value('urdf_file')).read_text(), spacing)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, '/baseball/reachability', qos)
        self.sub = self.create_subscription(Pitch, '/baseball/pitch', self.on_pitch, qos)
        self.pitch = None
        self.timer = self.create_timer(1 / rate, self.update)
        self.get_logger().info('Ready: full swing-path check; publishing scheduled ROS start timestamps.')

    def value(self, name):
        return self.get_parameter(name).value

    def on_pitch(self, pitch):
        self.pitch = pitch
        self.candidates = None
        self.last_reason = None
        self.update()

    def find_candidates(self):
        pitch = self.pitch
        position, velocity, acceleration = [
            np.array([vector.x, vector.y, vector.z])
            for vector in (pitch.release_position, pitch.initial_velocity, pitch.acceleration)
        ]
        mode = self.value('start_mode')
        self.reaction = self.value('reaction_time')
        radius = self.value('contact_radius')
        stamp = Time.from_msg(pitch.header.stamp, clock_type=self.get_clock().clock_type)
        transform = self.buffer.lookup_transform(pitch.header.frame_id, 'pelvis', stamp).transform
        translation, q = transform.translation, transform.rotation
        translation = np.array([translation.x, translation.y, translation.z])
        quaternion = np.array([q.x, q.y, q.z, q.w])
        rotation = R_from_quat(quaternion)
        points = self.model.positions @ rotation.T + translation
        self.landing_time = ground_time(position, velocity, acceleration,
                                        pitch.ground_z + pitch.ball_diameter / 2)
        preparation = self.model.Tready if mode == 'ready' else 0.
        candidates = []
        for phase, point in zip(self.model.times, points):
            windows = contact_windows(position, velocity, acceleration, point,
                                      radius + pitch.ball_diameter / 2, self.landing_time)
            candidates.extend((float(phase - preparation), entry, exit_time)
                              for entry, exit_time in windows)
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
            self.publish_result(*classify(self.candidates, elapsed, self.reaction, self.landing_time))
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
