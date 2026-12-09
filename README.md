# Setup
```sh
cd ~/robotws/cs133-baseball-project

source /opt/ros/jazzy/setup.bash

colcon build --symlink-install

source install/setup.bash
```

## To view robot URDF only

```sh
ros2 launch utils viewurdf.launch.py urdf:="$PWD/src/g1_baseball/urdf/g1_baseball.urdf"
```

## To view swing trajectory

```sh
ros2 launch g1_baseball display.launch.py
```

### One handed swing

```sh
ros2 run g1_baseball trajectory
```

### Two handed swing

```sh
ros2 run g1_baseball twohand_trajectory
```

### Running the Visualizer
```sh
ros2 launch g1_baseball baseball.launch.py
```

### Changing Sweet Spot
Note: default is 0.5

```sh
ros2 launch g1_baseball baseball.launch.py contact_distance:=0.40
```

### Throwing Pitches
Setup:

```sh
cd ~/robotws/cs133-baseball-project
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

Example pitches:

```sh
ros2 run g1_baseball pitch_example straight
ros2 run g1_baseball pitch_example left1
ros2 run g1_baseball pitch_example left2
ros2 run g1_baseball pitch_example left3
ros2 run g1_baseball pitch_example left4
ros2 run g1_baseball pitch_example left5
ros2 run g1_baseball pitch_example left6
ros2 run g1_baseball pitch_example right
ros2 run g1_baseball pitch_example edge_hit
```


Changing the contact point, contact velocity:

```sh
ros2 run g1_baseball pitch_target --contact 0.65 0.4 1.0 --time 10 --exit 0 2 1.2 --delay 10
```
