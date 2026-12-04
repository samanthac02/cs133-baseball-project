"""Read-only fixed-swing reachability: reachable, out_of_reach, or too_late.

Run before launching a pitch. Results on /baseball/reachability are JSON String
messages, keyed by pitch_id. This predicts a *new* execution of the existing
swing from its initial pose (or ready pose); it does not infer a running swing's
phase, command joints, solve a different swing, or implement collisions.

The existing IK is replayed offline. Its bat sweet-spot path is sampled at the
swing's dt and linearly refined to sample_spacing metres. Ball/sphere contact
windows are solved from quartic roots, avoiding pitch-time sampling. Reachable
is an estimate for this sampled nominal path, not a global robot workspace or
hardware safety guarantee. The pelvis is assumed stationary during the pitch.
"""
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
from utils.TransformHelpers import ep, eR
from utils.TrajectoryUtils import spline5


def swing_constants():
    """Read literal configuration from the actual swing without starting a node.

    Deliberately fail if these expressions cease to be literal constants rather
    than quietly evaluating arbitrary code or retaining stale copied settings.
    """
    tree = ast.parse(inspect.getsource(twohand_trajectory.TrajectoryNode))
    init = next(n for n in tree.body[0].body
                if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    wanted = {'contact_distance', 'grip_spacing', 'Tready', 'Tcontact', 'Tstop',
              'lam', 'gamma', 'dt', 'grip_position_tolerance'}
    values = {}
    for statement in init.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self':
                if target.attr in wanted:
                    values[target.attr] = float(ast.literal_eval(statement.value))
                elif target.attr in ('pcontact', 'vcontact'):
                    if ast.unparse(statement.value.func) != 'np.array':
                        raise ValueError('Unsupported swing contact configuration')
                    values[target.attr] = np.asarray(ast.literal_eval(statement.value.args[0]), dtype=float)
                elif target.attr == 'grip_orientation_tolerance':
                    if ast.unparse(statement.value.func) != 'np.radians':
                        raise ValueError('Unsupported swing orientation tolerance')
                    values[target.attr] = np.radians(ast.literal_eval(statement.value.args[0]))
            elif isinstance(target, ast.Name) and target.id in ('waistnames', 'suffixes'):
                values[target.id] = ast.literal_eval(statement.value)
            elif isinstance(target, ast.Subscript) and ast.unparse(target) == 'self.qready[self.activeindex]':
                expr = statement.value
                if ast.unparse(expr.func) != 'np.radians' or ast.unparse(expr.args[0].func) != 'np.array':
                    raise ValueError('Unsupported ready-pose configuration')
                values['qa_ready'] = np.radians(ast.literal_eval(expr.args[0].args[0]))
    required = wanted | {'pcontact', 'vcontact', 'grip_orientation_tolerance', 'waistnames', 'suffixes', 'qa_ready'}
    if required - values.keys():
        raise ValueError(f'Unsupported swing: missing constants {required - values.keys()}')
    return values


def chain_from_urdf(node, html, tip, expected):
    # Avoid KinematicChain.__init__, which waits for /robot_description.
    chain = KinematicChain.__new__(KinematicChain)
    chain.node = node
    chain.chain = parse_HTML(node, html, 'pelvis', tip)
    chain.steps = len(chain.chain)
    names = []
    for step in chain.chain:
        step.dof = None
        if step.type != JointType.FIXED:
            step.dof = len(names)
            names.append(step.name)
    chain.dofs = len(names)
    if names != expected:
        raise ValueError(f'Unexpected chain to {tip}: {names}')
    return chain


class SwingModel:
    # Reuse the actual swing's FK/IK methods without constructing its ROS node.
    both_fkin = twohand_trajectory.TrajectoryNode.both_fkin
    solve_ik = twohand_trajectory.TrajectoryNode.solve_ik
    skew = twohand_trajectory.TrajectoryNode.skew

    def __init__(self, node, urdf, spacing):
        c = swing_constants()
        self.__dict__.update(c)
        if min(self.dt, self.Tcontact, self.Tstop) <= 0 or self.Tready < 0:
            raise ValueError('Invalid swing phase durations')
        joints = [j for j in ET.fromstring(urdf).findall('joint')
                  if j.get('type') in ('revolute', 'continuous', 'prismatic')]
        names = [j.get('name') for j in joints]
        right = ['right_' + s for s in c['suffixes']]
        left = ['left_' + s for s in c['suffixes']]
        active = c['waistnames'] + right + left
        if len(active) != 17 or len(self.qa_ready) != 17:
            raise ValueError('This evaluator expects the existing 17-DOF swing')
        self.activeindex = np.array([names.index(n) for n in active])
        self.rightcolumns = np.arange(10)
        self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])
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
        self.rightchain = chain_from_urdf(node, urdf, 'bat_tip', c['waistnames'] + right + ['bat_tip_joint'])
        self.leftchain = chain_from_urdf(node, urdf, 'left_grip', c['waistnames'] + left)
        self.left_offset = np.array([0., 0., -self.contact_distance - self.grip_spacing])
        qa = self.qa_ready.copy()
        if np.any(qa < self.qmin[self.activeindex]) or np.any(qa > self.qmax[self.activeindex]):
            raise ValueError('Ready pose exceeds joint limits')
        # Quintic preparation has peak speed 1.875 * displacement / duration.
        if self.Tready and np.any(1.875 * np.abs(qa) / self.Tready > self.qspeed[self.activeindex] + 1e-9):
            raise ValueError('Preparation exceeds joint velocity limits')
        pstart, Rstart, _, _, RL, _ = self.both_fkin(qa)
        Rgrip = Rstart.T @ RL
        pstop = self.pcontact + .5 * self.Tstop * self.vcontact
        zero = np.zeros(3)
        samples = []
        previous = None
        rejected = 0
        for k in range(round((self.Tcontact + self.Tstop) / self.dt) + 1):
            t = k * self.dt
            pR, RR, JR, pL, RL, JL = self.both_fkin(qa)
            offset = RR @ self.left_offset
            grip_error = pR + offset - pL
            Rdesired = RR @ Rgrip
            angle = np.arccos(np.clip((np.trace(Rdesired.T @ RL) - 1) / 2, -1., 1.))
            valid = (np.linalg.norm(grip_error) <= self.grip_position_tolerance
                     and angle <= self.grip_orientation_tolerance)
            phase = self.Tready + t
            if valid:
                if previous is not None:
                    count = max(1, math.ceil(np.linalg.norm(pR - previous[1]) / spacing))
                    for alpha in np.linspace(0., 1., count + 1)[1:]:
                        samples.append((previous[0] + alpha * (phase - previous[0]),
                                        previous[1] + alpha * (pR - previous[1])))
                else:
                    samples.append((phase, pR.copy()))
                previous = (phase, pR.copy())
            else:
                rejected += 1
                previous = None
            if t < self.Tcontact:
                pd, vd = spline5(t, self.Tcontact, pstart, self.pcontact, zero, self.vcontact, zero, zero)
            else:
                pd, vd = spline5(t - self.Tcontact, self.Tstop, self.pcontact, pstop, self.vcontact, zero, zero, zero)
            J = np.vstack((JR[:3], JL[:3] - JR[:3] + self.skew(offset) @ JR[3:], JL[3:] - JR[3:]))
            xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error,
                                 self.lam * eR(Rdesired, RL)))
            qdot, _ = self.solve_ik(J, xr, qa)
            qa = np.clip(qa + self.dt * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])
            if not np.isfinite(qa).all():
                raise ValueError('Swing IK produced a nonfinite configuration')
        if not samples:
            raise ValueError('No swing points satisfy the two-hand grip tolerances')
        self.times = np.array([s[0] for s in samples])
        self.positions = np.array([s[1] for s in samples])
        node.get_logger().info(f'Loaded {len(samples)} swing points; excluded {rejected} grip-invalid samples; '
                               f'prepare={self.Tready:g}s, contact phase={self.Tcontact:g}s')


def real_roots(coefficients):
    coefficients = np.trim_zeros(np.asarray(coefficients, dtype=float), 'b')
    if len(coefficients) <= 1:
        return []
    roots = np.polynomial.polynomial.polyroots(coefficients)
    return sorted(float(r.real) for r in roots if abs(r.imag) <= 1e-7 * max(1., abs(r.real)))


def ground_time(position, velocity, acceleration, floor):
    if position[2] <= floor:
        return 0.
    roots = real_roots([position[2] - floor, velocity[2], .5 * acceleration[2]])
    return min((r for r in roots if r >= 0), default=math.inf)


def contact_windows(position, velocity, acceleration, center, radius, end):
    """Airborne times inside a sphere, including tangent contacts."""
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


def classify(candidates, elapsed, reaction_time):
    """Candidates are (swing time from selected start pose, entry, exit)."""
    if not candidates:
        return {'status': 'out_of_reach', 'reason': 'Airborne ball misses the sampled swing contact region.'}
    feasible = []
    for phase, entry, exit_time in candidates:
        intercept = max(entry, max(0., elapsed) + reaction_time + phase)
        if intercept <= exit_time + 1e-9:
            feasible.append((intercept, phase, exit_time))
    if not feasible:
        return {'status': 'too_late', 'reason': 'Ball crosses the swing region before a new swing can reach it.'}
    intercept, phase, exit_time = min(feasible)
    return {'status': 'reachable', 'reason': 'A delayed start of the modeled swing can reach the ball.',
            'intercept_after_release_s': intercept, 'swing_phase_s': phase,
            'start_after_release_s': intercept - phase,
            'remaining_start_delay_s': intercept - phase - elapsed,
            'window_closes_after_release_s': exit_time if math.isfinite(exit_time) else None}


def rotation_matrix(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(q).all() or norm < 1e-12:
        raise ValueError('Invalid pelvis TF quaternion')
    x, y, z, w = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class SwingReachability(Node):
    def __init__(self):
        super().__init__('swing_reachability')
        share = Path(get_package_share_directory('g1_baseball'))
        self.declare_parameter('urdf_file', str(share / 'urdf/g1_baseball.urdf'))
        self.declare_parameter('start_mode', 'initial')
        self.declare_parameter('reaction_time', .1)
        self.declare_parameter('contact_radius', .03175)
        self.declare_parameter('sample_spacing', .002)
        self.declare_parameter('update_rate_hz', 5.)
        spacing = self.get_parameter('sample_spacing').value
        rate = self.get_parameter('update_rate_hz').value
        if not math.isfinite(spacing) or not .0001 <= spacing <= .02:
            raise ValueError('sample_spacing must be in [0.0001, 0.02] metres')
        if not math.isfinite(rate) or not 0 < rate <= 50:
            raise ValueError('update_rate_hz must be in (0, 50]')
        self.model = SwingModel(self, Path(self.get_parameter('urdf_file').value).read_text(), spacing)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, '/baseball/reachability', qos)
        self.sub = self.create_subscription(Pitch, '/baseball/pitch', self.on_pitch, qos)
        self.pitch = None
        self.candidates = None
        self.last_status = None
        self.last_warning = None
        self.previous_elapsed = None
        self.timer = self.create_timer(1 / rate, self.update)
        self.get_logger().info('Ready: evaluating new swings only; no joint commands are published.')

    def on_pitch(self, pitch):
        self.pitch = pitch
        self.candidates = None
        self.last_status = None
        self.last_warning = None
        self.previous_elapsed = None
        self.pub.publish(String(data=json.dumps({'pitch_id': pitch.pitch_id, 'status': None,
                                                 'reason': 'Waiting for pitch validation and pelvis TF.'})))
        self.update()

    def prepare(self):
        p = self.pitch
        self.position = np.array([p.release_position.x, p.release_position.y, p.release_position.z])
        self.velocity = np.array([p.initial_velocity.x, p.initial_velocity.y, p.initial_velocity.z])
        self.acceleration = np.array([p.acceleration.x, p.acceleration.y, p.acceleration.z])
        mode = self.get_parameter('start_mode').value
        reaction = self.get_parameter('reaction_time').value
        radius = self.get_parameter('contact_radius').value
        if mode not in ('initial', 'ready') or not math.isfinite(reaction) or reaction < 0:
            raise ValueError('start_mode must be initial/ready; reaction_time must be finite and nonnegative')
        if not math.isfinite(radius) or radius < 0:
            raise ValueError('contact_radius must be finite and nonnegative')
        if (not np.isfinite(np.r_[self.position, self.velocity, self.acceleration, p.ball_diameter, p.ground_z]).all()
                or p.ball_diameter <= 0 or not p.header.frame_id):
            raise ValueError('Invalid pitch fields or missing ball_diameter; rebuild and restart baseball_sim')
        if abs(self.acceleration[0]) > 1e-9 or abs(self.acceleration[1]) > 1e-9 or self.acceleration[2] > 0:
            raise ValueError('Expected a Z-up ballistic pitch with downward or zero gravity')
        stamp = Time.from_msg(p.header.stamp, clock_type=self.get_clock().clock_type)
        transform = self.buffer.lookup_transform(p.header.frame_id, 'pelvis', stamp)
        tr, q = transform.transform.translation, transform.transform.rotation
        translation = np.array([tr.x, tr.y, tr.z])
        if not np.isfinite(translation).all():
            raise ValueError('Invalid pelvis TF translation')
        R = rotation_matrix([q.x, q.y, q.z, q.w])
        centers = self.model.positions @ R.T + translation
        self.floor_time = ground_time(self.position, self.velocity, self.acceleration,
                                      p.ground_z + p.ball_diameter / 2)
        self.mode, self.reaction = mode, reaction
        self.candidates = []
        for phase, center in zip(self.model.times, centers):
            phase -= self.model.Tready if mode == 'ready' else 0.
            windows = contact_windows(self.position, self.velocity, self.acceleration,
                                      center, radius + p.ball_diameter / 2, self.floor_time)
            self.candidates.extend((float(phase), lo, hi) for lo, hi in windows)

    def update(self):
        if self.pitch is None:
            return
        try:
            if self.candidates is None:
                self.prepare()
            p = self.pitch
            release_ns = p.header.stamp.sec * 10**9 + p.header.stamp.nanosec
            elapsed = (self.get_clock().now().nanoseconds - release_ns) / 1e9
            if elapsed < 0 or (self.previous_elapsed is not None and elapsed < self.previous_elapsed):
                raise ValueError('ROS clock moved backwards or pitch timestamp is in the future; launch a new pitch')
            self.previous_elapsed = elapsed
            result = classify(self.candidates, elapsed, self.reaction)
            if self.floor_time <= elapsed and self.candidates:
                result = {'status': 'too_late', 'reason': 'The ball has already reached the ground.'}
            result.update(pitch_id=p.pitch_id, frame_id=p.header.frame_id,
                          elapsed_since_release_s=elapsed, start_mode=self.mode,
                          reaction_time_s=self.reaction,
                          model='sampled fixed swing; stationary pelvis; new execution from selected pose')
            if result['status'] == 'reachable':
                t = result['intercept_after_release_s']
                result['ball_position'] = (self.position + self.velocity*t + .5*self.acceleration*t*t).tolist()
            self.pub.publish(String(data=json.dumps(result, allow_nan=False)))
            if result['status'] != self.last_status:
                self.get_logger().info(f"Pitch {p.pitch_id}: {result['status'].replace('_', ' ').upper()} — {result['reason']}")
                self.last_status = result['status']
        except (TransformException, ValueError) as exc:
            self.candidates = None
            reason = str(exc)
            self.pub.publish(String(data=json.dumps({'pitch_id': self.pitch.pitch_id,
                                                     'status': None, 'reason': reason})))
            if reason != self.last_warning:
                self.get_logger().warning('No reachability decision: ' + reason)
                self.last_warning = reason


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
