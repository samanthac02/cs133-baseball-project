"""Independent configurable ballistic baseball for RViz."""
import math
import json
from dataclasses import dataclass
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Point, Vector3
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker
from baseball_interfaces.msg import Pitch


DEFAULTS = {
    'frame_id': 'world',
    'start_position': [-16., 0., 1.8],
    'initial_velocity': [40., 0., 0.],
    'gravity': 9.81, 'ball_diameter': .074, 'ground_z': 0.,
    'marker_rate_hz': 60., 'release_delay_s': 0.,
    'contact_time_s': 0., 'contact_position': [.6, .2, 1.1],
    'exit_velocity': [2., 0., 1.2],
}


def validated(values):
    c = dict(values)
    for name in ('frame_id',):
        if not isinstance(c[name], str) or not c[name].strip() or c[name].startswith('/'):
            raise ValueError(f'{name} must be a nonempty TF frame without a leading slash')
    for name in ('start_position', 'initial_velocity', 'contact_position', 'exit_velocity'):
        v = np.asarray(c[name], dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError(f'{name} must have three finite numbers')
        c[name] = v.copy()
    for name in ('gravity', 'ball_diameter', 'ground_z', 'marker_rate_hz', 'release_delay_s', 'contact_time_s'):
        if not math.isfinite(c[name]):
            raise ValueError(f'{name} must be finite')
    for name in ('ball_diameter', 'marker_rate_hz'):
        if c[name] <= 0:
            raise ValueError(f'{name} must be positive')
    if c['marker_rate_hz'] > 1000:
        raise ValueError('marker_rate_hz must be <= 1000')
    if c['release_delay_s'] < 0:
        raise ValueError('release_delay_s must be nonnegative')
    if c['contact_time_s'] < 0:
        raise ValueError('contact_time_s must be nonnegative (0 selects automatic contact)')
    if c['contact_time_s'] > 0:
        t = c['contact_time_s']
        acceleration = np.array([0., 0., -c['gravity']])
        c['initial_velocity'] = (c['contact_position'] - c['start_position'] - .5 * acceleration * t**2) / t
    if c['gravity'] < 0:
        raise ValueError('gravity must be nonnegative')
    if c['start_position'][2] < c['ground_z'] + c['ball_diameter'] / 2:
        raise ValueError('release center must not be below the ground-contact height')
    return c


def vector(values, cls=Vector3):
    return cls(x=float(values[0]), y=float(values[1]), z=float(values[2]))


@dataclass
class Segment:
    time: float
    position: np.ndarray
    velocity: np.ndarray
    gravity: float

    def state(self, time):
        dt = time - self.time
        acceleration = np.array([0., 0., -self.gravity])
        return (self.position + self.velocity * dt + .5 * acceleration * dt**2,
                self.velocity + acceleration * dt)

    def ground_time(self, floor):
        height = self.position[2] - floor
        if height <= 0:
            return self.time
        vz = self.velocity[2]
        if self.gravity == 0:
            return self.time + height / -vz if vz < 0 else math.inf
        root = math.sqrt(vz * vz + 2 * self.gravity * height)
        # Avoid cancellation for a very fast downward pitch.
        dt = 2 * height / (root - vz) if vz < 0 else (vz + root) / self.gravity
        return self.time + dt


class BaseballSim(Node):
    def __init__(self):
        super().__init__('baseball_sim')
        for name, value in DEFAULTS.items():
            self.declare_parameter(name, value)
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
        self.marker_pub = self.create_publisher(Marker, '/baseball/marker', retained)
        self.pitch_pub = self.create_publisher(Pitch, '/baseball/pitch', retained)
        self.hit_sub = self.create_subscription(String, '/baseball/hit', self.on_hit, 10)
        self.service = self.create_service(Trigger, '/baseball/launch', self.launch)
        self.timer = None
        self.active = False
        self.pitch_id = 0
        self.position = None
        self.get_logger().info('Ready: call /baseball/launch (std_srvs/srv/Trigger)')

    def launch(self, request, response):
        if self.active:
            response.success = False
            response.message = 'A pitch is already in flight'
            return response
        try:
            config = validated({k: self.get_parameter(k).value for k in DEFAULTS})
        except (ValueError, TypeError, OverflowError) as exc:
            response.success = False
            response.message = str(exc)
            return response
        self.config = config
        self.release_ns = self.get_clock().now().nanoseconds + round(config['release_delay_s'] * 1e9)
        self.pitch_id += 1
        self.segment = Segment(0., config['start_position'], config['initial_velocity'], config['gravity'])
        self.previous_time = 0.
        self.active = True
        self.hit = False
        self.position = config['start_position'].copy()
        pitch = Pitch()
        pitch.header.frame_id = config['frame_id']
        pitch.header.stamp = self.stamp(0.)
        pitch.pitch_id = self.pitch_id
        pitch.release_position = vector(self.position, Point)
        pitch.initial_velocity = vector(config['initial_velocity'])
        pitch.acceleration = vector([0., 0., -config['gravity']])
        pitch.ball_diameter = config['ball_diameter']
        pitch.ground_z = config['ground_z']
        pitch.contact_time_s = config['contact_time_s']
        self.pitch_pub.publish(pitch)
        self.publish_marker()
        if self.timer is not None:
            self.destroy_timer(self.timer)
        self.timer = self.create_timer(1. / config['marker_rate_hz'], self.update)
        if self.segment.ground_time(self.floor) == 0.:
            self.active = False
        response.success = True
        response.message = f"Scheduled pitch {self.pitch_id}; release delay={config['release_delay_s']:g}s"
        self.get_logger().info(response.message)
        return response

    def on_hit(self, message):
        if not self.active or self.hit:
            return
        event = json.loads(message.data)
        if event['pitch_id'] != self.pitch_id or event['release_ns'] != self.release_ns:
            return
        elapsed = (event['stamp_ns'] - self.release_ns) / 1e9
        age = (self.get_clock().now().nanoseconds - event['stamp_ns']) / 1e9
        if elapsed < 0 or not 0 <= age <= .25 or elapsed >= self.segment.ground_time(self.floor):
            return
        position, incoming = self.segment.state(elapsed)
        if np.linalg.norm(position - event['bat_position']) > self.config['ball_diameter'] / 2 + .025:
            return
        if 'strike_velocity' in event:
            # You set strike_velocity on the swing node: the ball leaves with it (world frame).
            outgoing = np.array(event['strike_velocity'], dtype=float)
        elif self.config['contact_time_s'] > 0:
            outgoing = self.config['exit_velocity'].copy()
        else:
            direction = -incoming[:2]
            speed = np.linalg.norm(direction)
            direction = direction / speed if speed > 1e-6 else np.array([-1., 0.])
            outgoing = np.array([1.5 * direction[0], 1.5 * direction[1], 1.2])
        self.segment = Segment(elapsed, position, outgoing, max(self.config['gravity'], 1.5))
        self.hit = True
        self.get_logger().info(f'Pitch {self.pitch_id}: HIT; playing rebound animation')
        self.update()

    @property
    def floor(self):
        return self.config['ground_z'] + self.config['ball_diameter'] / 2

    def stamp(self, elapsed):
        return Time(nanoseconds=self.release_ns + round(elapsed * 1e9),
                    clock_type=self.get_clock().clock_type).to_msg()

    def update(self):
        if not self.active:
            return
        now_ns = self.get_clock().now().nanoseconds
        elapsed = (now_ns - self.release_ns) / 1e9
        if elapsed < 0:
            return
        if elapsed < self.previous_time:
            self.active = False
            self.get_logger().warning('ROS clock moved backwards; pitch stopped at last pose')
            return
        if elapsed == self.previous_time:
            return
        ground_time = self.segment.ground_time(self.floor)
        end = min(elapsed, ground_time)
        self.position = self.segment.state(end)[0]
        if elapsed >= ground_time:
            self.position[2] = self.floor
            self.active = False
        self.previous_time = elapsed
        self.publish_marker()

    def publish_marker(self):
        marker = Marker()
        marker.header.frame_id = self.config['frame_id']
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'baseball'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position = vector(self.position, Point)
        marker.pose.orientation.w = 1.
        marker.scale = vector([self.config['ball_diameter']] * 3)
        marker.color.r = marker.color.g = marker.color.b = marker.color.a = 1.
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = BaseballSim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
