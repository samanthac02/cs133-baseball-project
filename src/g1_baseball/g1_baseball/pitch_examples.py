import argparse
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.srv import SetParametersAtomically
from std_srvs.srv import Trigger


GRAVITY = .01792

PRESETS = {
    'straight': ([2.4, .4, 1.6], [-.2444, 0., 0.], 5., 'reachable'),
    'left1': ([.6, 2., 1.8], [0., -.2, 0.], 5., 'reachable'),
    'left2': ([.8, 2., 1.8], [0., -.2, 0.], 5., 'reachable'),
    'left3': ([.6, 2., 2.], [0., -.2, 0.], 5., 'reachable'),
    'left4': ([.6, 2., 1.5], [0., -.2, 0.], 5., 'reachable'),
    'left5': ([.4, 2., 1.8], [0., -.2, 0.], 5., 'reachable but goes through body'),
    'left6': ([-.2, 2., 1.8], [.08, -.2, 0.], 5., 'reachable but weird joints'),
    'right': ([.8, -1.6, 1.8], [0., .2, 0.], 5., 'reachable'),
    'edge_hit': ([-1.208, .85, 1.8], [.2, 0., 0.], 5., 'reachable near the boundary'),
    'body': ([.0, 2., 1.8], [0., -.2, 0.], 300., 'reachable'),
}


def settings(example):
    position, velocity, delay, _ = PRESETS[example]
    return {'frame_id': 'world', 'start_position': position, 'initial_velocity': velocity,
            'gravity': GRAVITY, 'ball_diameter': .075, 'ground_z': 0., 'release_delay_s': delay,
            'contact_time_s': 0.}


def call(node, service_type, name, request):
    client = node.create_client(service_type, name)
    try:
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError('Start ros2 launch g1_baseball baseball.launch.py demo:=true first')
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=5.)
        if not future.done():
            raise RuntimeError(f'{name} did not respond')
        return future.result()
    finally:
        node.destroy_client(client)


def launch_pitch(node, values):
    parameters = [Parameter(name, value=value).to_parameter_msg()
                  for name, value in values.items()]
    response = call(node, SetParametersAtomically, '/baseball_sim/set_parameters_atomically',
                    SetParametersAtomically.Request(parameters=parameters))
    if not response.result.successful:
        raise RuntimeError(response.result.reason)
    response = call(node, Trigger, '/baseball/launch', Trigger.Request())
    if not response.success:
        raise RuntimeError(response.message)
    return response.message


def launch_example(node, example):
    return launch_pitch(node, settings(example))


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('example', nargs='?', choices=PRESETS)
    selected = parser.parse_args(args).example
    if selected is None:
        for name, preset in PRESETS.items():
            print(f'{name:12} {preset[-1]}')
        return 0
    rclpy.init(args=[])
    node = Node('pitch_example')
    try:
        message = launch_example(node, selected)
        print(f'{selected}: {message}. Expected: {PRESETS[selected][-1]}.')
        return 0
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f'Could not launch example: {error}', file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
