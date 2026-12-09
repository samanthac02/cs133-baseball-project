from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    share = Path(get_package_share_directory('g1_baseball'))
    simulation_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    config = {'use_sim_time': simulation_time}
    if LaunchConfiguration('demo').perform(context).lower() == 'true':
        config.update(start_position=[-1.208, .4, 1.8], initial_velocity=[.2, 0., 0.],
                      gravity=.01792, release_delay_s=3.)
    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': (share / 'urdf/g1_baseball.urdf').read_text(),
                          'publish_frequency': 100., 'use_sim_time': simulation_time}]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             condition=IfCondition(LaunchConfiguration('publish_world_tf')),
             arguments=['--x', '0', '--y', '0', '--z', LaunchConfiguration('pelvis_height'),
                        '--roll', '0', '--pitch', '0', '--yaw', '0',
                        '--frame-id', 'world', '--child-frame-id', 'pelvis'],
             parameters=[{'use_sim_time': simulation_time}]),
        Node(package='g1_baseball', executable='baseball_sim', output='screen', parameters=[config]),
        Node(package='g1_baseball', executable='swing_reachability', output='screen',
             condition=IfCondition(LaunchConfiguration('auto_swing')),
             parameters=[{'use_sim_time': simulation_time,
                          'contact_distance': float(LaunchConfiguration('contact_distance').perform(context))}]),
        Node(package='rviz2', executable='rviz2', name='baseball_rviz',
             condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', str(share / 'rviz/baseball.rviz')],
             parameters=[{'use_sim_time': simulation_time}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('auto_swing', default_value='true'),
        DeclareLaunchArgument('demo', default_value='false'),
        DeclareLaunchArgument('publish_world_tf', default_value='true'),
        DeclareLaunchArgument('pelvis_height', default_value='0.8'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('contact_distance', default_value='0.50'),
        OpaqueFunction(function=nodes),
    ])
