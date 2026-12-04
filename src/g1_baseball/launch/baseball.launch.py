"""Run the independent baseball; optionally open its RViz configuration."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('g1_baseball'))
    return LaunchDescription([
        DeclareLaunchArgument('publish_world_tf', default_value='true',
                              description='Disable when another node provides world -> pelvis'),
        DeclareLaunchArgument('pelvis_height', default_value='0.8',
                              description='Assumed pelvis height above ground, metres'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='baseball_world_to_pelvis',
             condition=IfCondition(LaunchConfiguration('publish_world_tf')),
             arguments=['--x', '0', '--y', '0', '--z', LaunchConfiguration('pelvis_height'),
                        '--roll', '0', '--pitch', '0', '--yaw', '0',
                        '--frame-id', 'world', '--child-frame-id', 'pelvis'],
             parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}]),
        Node(package='g1_baseball', executable='baseball_sim', output='screen',
             parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}]),
        Node(package='rviz2', executable='rviz2', name='baseball_rviz',
             condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', str(share / 'rviz' / 'baseball.rviz')],
             parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}]),
    ])
