# Immutable release state. SI units; acceleration is in header.frame_id.
# header.stamp is the ROS-clock release time, never publication time.
std_msgs/Header header
uint64 pitch_id
geometry_msgs/Point release_position
geometry_msgs/Vector3 initial_velocity
geometry_msgs/Vector3 acceleration

# Launch-snapshot geometry for airborne reachability checks (metres).
float64 ball_diameter
float64 ground_z

float64 contact_time_s
