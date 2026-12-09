from setuptools import find_packages, setup
from glob import glob

package_name = 'g1_baseball'

# Create a mapping of other files to be copied in the src -> install
# build.  This is a list of tuples.  The first entry in the tuple is
# the install folder into which to place things.  The second entry is
# a list of files to place into that folder.
otherfiles = [
        ('share/' + package_name + '/meshes', glob('meshes/*')),
        ('share/' + package_name + '/urdf',   glob('urdf/*')),
        ('share/' + package_name + '/orig_unitree', glob('orig_unitree/*')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ]+otherfiles,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@todo.todo',
    description='Unitree G1 with a baseball bat fixed to hand.',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'trajectory = g1_baseball.trajectory:main',
            'twohand_trajectory = g1_baseball.twohand_trajectory:main',
            'baseball_sim = g1_baseball.baseball_sim:main',
            'swing_reachability = g1_baseball.swing_reachability:main',
            'pitch_example = g1_baseball.pitch_examples:main',
            'pitch_target = g1_baseball.pitch_target:main'
        ],
    },
)
