import json
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, String
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener, TransformException
from baseball_interfaces.msg import Pitch
from utils.TransformHelpers import R_from_quat
from utils.TrajectoryUtils import goto5
from .swing_model import SwingModel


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


def candidate_times(windows, count=10):
    if not windows:
        return np.array([])
    starts, ends = np.asarray(windows).T
    lengths = ends - starts
    distances = np.linspace(0., lengths.sum(), count)
    cumulative = np.r_[0., np.cumsum(lengths)]
    indices = np.minimum(np.searchsorted(cumulative[1:], distances, side='right'), len(starts) - 1)
    return starts[indices] + distances - cumulative[indices]


def interpolate(plan, elapsed):
    times, positions = plan['times'], plan['positions']
    if elapsed <= times[0]:
        return positions[0].copy(), np.zeros(positions.shape[1])
    if elapsed >= times[-1]:
        return positions[-1].copy(), np.zeros(positions.shape[1])
    index = np.searchsorted(times, elapsed, side='left')
    duration = times[index] - times[index - 1]
    velocity = (positions[index] - positions[index - 1]) / duration
    return positions[index - 1] + (elapsed - times[index - 1]) * velocity, velocity


class SwingReachability(Node):
    def __init__(self):
        super().__init__('swing_reachability')
        self.declare_parameter('contact_distance', .50)    # sweet spot: meters from the right hand along the bat
        self.model = SwingModel(self.value('contact_distance'))
        for name, value in {'start_mode': 'initial', 'reaction_time': .25,
                            'swing_duration_s': self.model.Tcontact, 'candidate_count': 10,
                            'prediction_horizon_s': 30., 'max_start_lateness_s': .05}.items():
            self.declare_parameter(name, value)
        # Bat velocity at contact [m/s, pelvis frame]; used to plan and check the swing,
        # and sent with the hit as the ball's exit velocity. Read at the start of each pitch.
        self.default_strike_velocity = self.model.strike_velocity.copy()
        self.declare_parameter('strike_velocity', [float(v) for v in self.default_strike_velocity])
        self.strike_velocity = self.default_strike_velocity.copy()
        self.mode = self.value('start_mode')
        self.rest = self.model.q0.copy() if self.mode == 'initial' else self.model.qready.copy()
        self.position, self.velocity = self.rest.copy(), np.zeros(self.model.N)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, '/baseball/reachability', retained)
        self.hit_pub = self.create_publisher(String, '/baseball/hit', 10)
        self.status_pub = self.create_publisher(String, '/baseball/swing_status', retained)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.target_pub = self.create_publisher(Marker, '/contact_target', retained)
        self.sub = self.create_subscription(Pitch, '/baseball/pitch', self.on_pitch, retained)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.cancel = Event()
        self.job = None
        self.pitch = None
        self.motion = None
        self.seen = set()
        self.state = 'IDLE'
        self.last_clock_ns = self.get_clock().now().nanoseconds
        self.timer = self.create_timer(self.model.dt, self.update)
        self.status('IDLE')
        self.get_logger().info(f"Ready: estimates {self.value('candidate_count')} contact poses, then verifies and executes one ranked swing")

    def value(self, name):
        return self.get_parameter(name).value

    def status(self, state, detail=''):
        self.state = state
        message = {'state': state, 'pitch_id': self.pitch.pitch_id if self.pitch else None,
                   'detail': detail}
        self.status_pub.publish(String(data=json.dumps(message)))
        self.get_logger().info(f'{state}: {detail}')

    def result(self, pitch, reachable, start_ns=None):
        stamp = None
        if start_ns is not None:
            sec, nanosec = divmod(int(start_ns), 10**9)
            stamp = {'sec': sec, 'nanosec': nanosec}
        self.pub.publish(String(data=json.dumps({'pitch_id': pitch.pitch_id,
            'reachable': bool(reachable), 'swing_start_stamp': stamp})))

    def on_pitch(self, pitch):
        key = (pitch.pitch_id, pitch.header.stamp.sec, pitch.header.stamp.nanosec)
        if key in self.seen:
            return
        self.seen.add(key)
        if self.state != 'IDLE':
            self.result(pitch, False)
            self.get_logger().warning(f'Pitch {pitch.pitch_id}: BUSY; current motion will finish first')
            return
        self.pitch = pitch
        self.release_ns = pitch.header.stamp.sec * 10**9 + pitch.header.stamp.nanosec
        self.contact_reported = False
        self.status('PLANNING', 'waiting for pitch-frame transform')

    def plan_candidates(self, pitch, rotation, translation, duration, count):
        position, velocity, acceleration = [np.array([v.x, v.y, v.z]) for v in
            (pitch.release_position, pitch.initial_velocity, pitch.acceleration)]
        landing = ground_time(position, velocity, acceleration, pitch.ground_z + pitch.ball_diameter / 2)
        end = landing if math.isfinite(landing) else self.horizon
        latest = np.nextafter(end, 0.)
        count = max(2, int(count))
        if pitch.contact_time_s > 0:
            hit_times = np.array([pitch.contact_time_s]) if pitch.contact_time_s < end else np.array([])
            fallback_times = hit_times
        else:
            # Retain the original potential-hit candidates
            windows = contact_windows(position, velocity, acceleration, translation,
                                      self.model.reach_radius, np.nextafter(end, 0.))
            hit_times = candidate_times(windows, count)

            fallback_times = np.array([])
            if latest > 0:
                samples = np.linspace(0., latest, count + 1)[1:]

                # Include closest approaches to the pelvis.
                d = position - translation
                roots = real_roots([np.dot(d, velocity), np.dot(velocity, velocity) + np.dot(d, acceleration), 1.5 * np.dot(velocity, acceleration), .5 * np.dot(acceleration, acceleration)])
                roots = roots[(roots > 0) & (roots <= latest)]
                fallback_times = np.unique(np.r_[hit_times, samples, roots])

        self.full_plans_tried = 0

        def candidate(arrival):
            point = (position + velocity * arrival + .5 * acceleration * arrival**2)
            return {'target': rotation.T @ (point - translation),
                'incoming': rotation.T @ (velocity + acceleration * arrival),
                'world_target': point, 'contact_time': float(arrival)
            }

        def evaluate(item, require_hit):
            self.full_plans_tried += 1
            plan = self.model.evaluate(item['target'], item['incoming'], duration, self.mode == 'initial', require_hit=require_hit)
            if plan is not None:
                plan.update(item, rotation=rotation, translation=translation)
                plan['start_delay'] = (plan['contact_time'] - plan['contact_offset'])
            return plan

        # First pass: preserve the original hit-only search.
        estimates = []
        for arrival in hit_times:
            if self.cancel.is_set():
                return None
            item = candidate(arrival)
            score = self.model.estimate(item['target'], item['incoming'], duration)
            if score is not None:
                item['estimate_score'] = score
                estimates.append(item)

        estimates.sort(key=lambda item: item['estimate_score'], reverse=True)

        for item in estimates:
            if self.cancel.is_set():
                return None
            plan = evaluate(item, require_hit=True)
            if plan is not None:
                return plan

        # Second pass: bypass the coarse estimate and evaluate
        # all fallback candidates using the full planner.
        best_miss = None
        for arrival in fallback_times:
            if self.cancel.is_set():
                return None

            plan = evaluate(candidate(arrival), require_hit=False)
            if plan is None:
                continue

            # A full evaluation may discover a hit that the coarse
            # estimate rejected. Prefer it over any miss.
            if plan['verified_hit']:
                return plan

            if (best_miss is None
                or (plan['miss_distance'], -plan['score'])
                < (best_miss['miss_distance'], -best_miss['score'])):
                best_miss = plan

        return best_miss

    def start_planning(self):
        stamp = Time.from_msg(self.pitch.header.stamp, clock_type=self.get_clock().clock_type)
        transform = self.buffer.lookup_transform(self.pitch.header.frame_id, 'pelvis', stamp).transform
        p, q = transform.translation, transform.rotation
        rotation = R_from_quat(np.array([q.x, q.y, q.z, q.w]))
        translation = np.array([p.x, p.y, p.z])
        strike = np.asarray(self.value('strike_velocity'), dtype=float)
        if strike.shape != (3,) or not np.all(np.isfinite(strike)):
            raise ValueError('strike_velocity must be 3 finite numbers [x, y, z] in m/s')
        self.strike_velocity = strike
        self.model.strike_velocity = strike.copy()
        self.get_logger().info('Strike velocity [pelvis, m/s]: ' + np.array2string(strike, precision=3))
        self.reaction = self.value('reaction_time')
        self.horizon = self.value('prediction_horizon_s')
        self.job = self.pool.submit(self.plan_candidates, self.pitch, rotation, translation,
                                   self.value('swing_duration_s'), self.value('candidate_count'))

    def finish_planning(self):
        chosen = self.job.result()
        self.job = None
        elapsed = (self.get_clock().now().nanoseconds - self.release_ns) / 1e9
        if chosen is None or chosen['start_delay'] < elapsed + self.reaction:
            reason = 'TOO LATE' if chosen is not None else 'NO VALID SWING'
            self.result(self.pitch, False)
            self.status('IDLE', reason)
            return
        self.motion = chosen
        self.get_logger().info(f"Scheduled swing: predicted miss distance="
                               f"{1000 * chosen['miss_distance']:.1f} mm")
        self.start_ns = self.release_ns + round(chosen['start_delay'] * 1e9)
        self.result(self.pitch, True, self.start_ns)
        kind = ('VERIFIED HIT ATTEMPT' if chosen['verified_hit'] else 'BEST-EFFORT MISS')
        self.status('WAITING', f"{kind}; contact time={chosen['contact_time']:.3f}s; "
            f"predicted contact error="
            f"{1000 * chosen['miss_distance']:.1f} mm; "
            f"{self.full_plans_tried} full motion(s) checked")
        marker = Marker()
        marker.header = Header(stamp=self.get_clock().now().to_msg(), frame_id=self.pitch.header.frame_id)
        marker.ns, marker.id, marker.type, marker.action = 'contact_target', 0, Marker.SPHERE, Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, chosen['world_target'])
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = .04
        marker.color.r = marker.color.a = 1.
        self.target_pub.publish(marker)

    def begin_return(self, now_ns):
        self.return_start = now_ns
        self.return_position = self.position.copy()
        self.return_duration = max(self.model.Tready,
            float(np.max(1.875 * abs(self.rest - self.position) / self.model.qspeed)))
        self.status('RETURNING')

    def update(self):
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        if now_ns < self.last_clock_ns:
            self.cancel.set()
            self.motion = None
            self.velocity = np.zeros(self.model.N)
            if self.pitch is not None:
                self.result(self.pitch, False)
            self.status('STOPPED', 'ROS clock moved backwards; restart the node')
        self.last_clock_ns = now_ns
        if self.state == 'PLANNING':
            try:
                if self.job is None:
                    self.start_planning()
                if self.job.done():
                    self.finish_planning()
            except TransformException:
                p, v, a = [np.array([x.x, x.y, x.z]) for x in
                    (self.pitch.release_position, self.pitch.initial_velocity, self.pitch.acceleration)]
                landing = ground_time(p, v, a, self.pitch.ground_z + self.pitch.ball_diameter / 2)
                deadline = landing if math.isfinite(landing) else self.value('prediction_horizon_s')
                if (now_ns - self.release_ns) / 1e9 >= deadline:
                    self.result(self.pitch, False)
                    self.status('IDLE', 'TF UNAVAILABLE before pitch ended')
            except Exception as error:
                self.job = None
                self.result(self.pitch, False)
                self.status('IDLE', 'PLANNING FAILED: ' + str(error))
        if self.state == 'WAITING' and now_ns >= self.start_ns:
            if (now_ns - self.start_ns) / 1e9 > self.value('max_start_lateness_s'):
                self.result(self.pitch, False)
                self.motion = None
                self.status('IDLE', 'MISSED START')
            else:
                self.status('SWINGING')
        if self.state == 'SWINGING':
            elapsed = (now_ns - self.start_ns) / 1e9
            self.position, self.velocity = interpolate(self.motion, elapsed)
            if elapsed >= self.motion['contact_offset'] and not self.contact_reported:
                self.contact_reported = True
                p = self.model.both_fkin(self.position[self.model.activeindex])[0]
                world = self.motion['rotation'] @ p + self.motion['translation']
                t = (now_ns - self.release_ns) / 1e9
                p0, v0, a = [np.array([v.x, v.y, v.z]) for v in
                    (self.pitch.release_position, self.pitch.initial_velocity, self.pitch.acceleration)]
                distance = np.linalg.norm(world - (p0 + v0 * t + .5 * a * t**2))
                if distance <= self.pitch.ball_diameter / 2 + .025:
                    hit = {'pitch_id': self.pitch.pitch_id, 'release_ns': self.release_ns,
                           'stamp_ns': now_ns, 'bat_position': world.tolist()}
                    # Only a strike velocity you set is used as the ball's exit velocity;
                    # with the default, baseball_sim keeps its original rebound.
                    if not np.allclose(self.strike_velocity, self.default_strike_velocity):
                        hit['strike_velocity'] = (self.motion['rotation'] @ self.strike_velocity).tolist()
                    self.hit_pub.publish(String(data=json.dumps(hit)))
                    self.get_logger().info(f'HIT: ball-to-bat distance={1000 * distance:.2f} mm')
                else:
                    self.get_logger().info(f'MISS: ball-to-bat distance={1000 * distance:.2f} mm')
            if elapsed >= self.motion['times'][-1]:
                self.begin_return(now_ns)
        if self.state == 'RETURNING':
            elapsed = min((now_ns - self.return_start) / 1e9, self.return_duration)
            self.position, self.velocity = goto5(elapsed, self.return_duration, self.return_position, self.rest)
            if elapsed >= self.return_duration:
                self.position, self.velocity = self.rest.copy(), np.zeros(self.model.N)
                self.motion = None
                self.status('IDLE', 'ready for the next pitch')
        self.joint_pub.publish(JointState(header=Header(stamp=now.to_msg()), name=self.model.jointnames,
                                         position=self.position.tolist(), velocity=self.velocity.tolist()))

    def close(self):
        self.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.model.destroy_node()
        self.destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SwingReachability()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
