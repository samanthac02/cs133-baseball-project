import argparse
import sys

import rclpy
from rclpy.node import Node
from .pitch_examples import GRAVITY, launch_pitch


START_POSITION = [.6, 2., 1.8]
CONTACT_POSITION = [0.65, .4, 1.0]
CONTACT_TIME = 10.
EXIT_VELOCITY = [0., 2., 1.2]
RELEASE_DELAY = 10.


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', nargs=3, type=float, default=START_POSITION, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--contact', nargs=3, type=float, default=CONTACT_POSITION, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--time', type=float, default=CONTACT_TIME, help='seconds from ball release to contact')
    parser.add_argument('--exit', nargs=3, type=float, default=EXIT_VELOCITY, metavar=('VX', 'VY', 'VZ'))
    parser.add_argument('--delay', type=float, default=RELEASE_DELAY)
    target = parser.parse_args(args)
    if target.time <= 0:
        parser.error('--time must be positive')
    values = {'frame_id': 'world', 'start_position': target.start, 'contact_position': target.contact,
              'contact_time_s': target.time, 'exit_velocity': target.exit, 'release_delay_s': target.delay,
              'gravity': GRAVITY, 'ball_diameter': .075, 'ground_z': 0.}
    rclpy.init(args=[])
    node = Node('pitch_target')
    try:
        print(launch_pitch(node, values))
        print(f'Contact: {target.contact} at {target.time:g}s; ball exit velocity: {target.exit} m/s')
        return 0
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f'Could not launch target: {error}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
