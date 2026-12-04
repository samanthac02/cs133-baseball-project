'''
twohand_trajectory.py

Two-handed swing

Node:    /trajectory
Publish: /joint_states    sensor_msgs/JointState

This publishes a kinematic animation for RVIZ.
'''

import rclpy
import numpy as np

from asyncio import Future
from pathlib import Path
import xml.etree.ElementTree as ET

from math               import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from ament_index_python.packages import get_package_share_directory
from hw5code.KinematicChain import KinematicChain
from utils.TransformHelpers import *
from utils.TrajectoryUtils import *



#
# Trajectory Generator Node Class
#
# This inherits all the standard ROS node stuff, but adds an
# update() method to be called regularly by an internal timer
# and a shutdown() method to stop the timer.
#
# Arguments are the node name and a future object.
#
class TrajectoryNode(Node):

    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object.
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Find the installed package and robot description.
        packagepath = Path(get_package_share_directory('g1_baseball'))

        self.declare_parameter('urdf_file', str(packagepath / 'urdf' / 'g1_baseball.urdf'))

        urdf_file = self.get_parameter('urdf_file').value
        robot = ET.parse(urdf_file).getroot()

        # Define the list of movable joints from the URDF.
        joints = [
            joint for joint in robot.findall('joint')
            if joint.get('type') in ('revolute', 'continuous', 'prismatic')
        ]

        self.jointnames = [joint.get('name') for joint in joints]
        self.N = len(self.jointnames)

        # Map a joint name to its index in the joint vector.
        self.jointindex = {name: i for i, name in enumerate(self.jointnames)}

        self.contact_distance = 0.50    # Location of ball contact on the bat
        self.slidername = 'bat_tip_joint'
        self.sliderindex = self.jointindex[self.slidername]

        self.grip_spacing = 0.08 # distance from right hand to left hand on bat
        self.left_offset = np.array([0.0, 0.0, -self.contact_distance - self.grip_spacing])

        waistnames = [
            'waist_yaw_joint',
            'waist_roll_joint',
            'waist_pitch_joint',
        ]

        suffixes = [
            'shoulder_pitch_joint',
            'shoulder_roll_joint',
            'shoulder_yaw_joint',
            'elbow_joint',
            'wrist_roll_joint',
            'wrist_pitch_joint',
            'wrist_yaw_joint',
        ]

        rightnames = ['right_' + s for s in suffixes]
        leftnames = ['left_' + s for s in suffixes]

        # Active joints in the pelvis-to-bat kinematic chain.
        self.activenames = waistnames + rightnames + leftnames

        self.activeindex = np.array([self.jointindex[name] for name in self.activenames])

        self.rightcolumns = np.arange(10)
        self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])
        
        self.elbowcolumns = np.array([self.activenames.index('right_elbow_joint'), self.activenames.index('left_elbow_joint')])

        self.rightchain = KinematicChain(self, 'pelvis', 'bat_tip', waistnames + rightnames + [self.slidername])
        self.leftchain = KinematicChain(self, 'pelvis', 'left_grip', waistnames + leftnames)

        # Physical position and velocity limits from the URDF
        self.qmin = np.full(self.N, -np.inf)
        self.qmax = np.full(self.N, np.inf)
        self.qspeed = np.full(self.N, np.inf)

        for joint in joints:
            i = self.jointindex[joint.get('name')]
            limit = joint.find('limit')
            if limit is None:
                continue
            if joint.get('type') != 'continuous':
                self.qmin[i] = float(limit.get('lower'))
                self.qmax[i] = float(limit.get('upper'))
            if limit.get('velocity') is not None:
                self.qspeed[i] = float(limit.get('velocity'))

        # Define the initial joint configuration
        self.q0 = np.zeros(self.N)
        self.q0[self.sliderindex] = self.contact_distance
        self.qc = self.q0.copy()


        # Ready configuration.
        self.qready = self.q0.copy()

        # Initial position before swing
        self.qready[self.activeindex] = np.radians(np.array([
            # Waist
            -30.000000,
            0.000000,
            0.000000,

            # Right arm
            -5.671858,    
            -8.240805,   
            17.358026,  
            -29.334768,    
            11.225728,
            31.608298, 
            -24.248279,  

            # Left arm
            -18.361127,    
            -21.015172,   
            -34.339709,  
            36.959159,
            5.902497,
            -10.934463, 
            45.202838,    
        ]))

        # Ensure all joints are within limits
        for q in (self.q0, self.qready):
            if np.any(q < self.qmin) or np.any(q > self.qmax):
                raise ValueError("Initial or ready pose exceeds joint limits")

        # Compute the matched starting pose for the Cartesian swing.
        self.qa_ready = self.qready[self.activeindex].copy()
        pR, RR, _, pL, RL, _ = self.both_fkin(self.qa_ready)

        self.pstart = pR.copy()
        self.Rgrip = RR.T @ RL

        # Changeable parameters (will be replaced with baseball)
        self.pcontact = np.array([0.792, 0.1, 0.104])
        self.vcontact = np.array([-0.01703, 0.13487, 0.06339])
        

        # Phase durations
        self.Tready = 4.0
        self.Tcontact = 5.0
        self.Tstop = 1.0
        self.Thold = 2.0

        self.pstop = self.pcontact + 0.5 * self.Tstop * self.vcontact


        # IK parameters.
        self.lam = 20.0
        self.gamma = 0.01


        # Low priority orientation task
        self.use_orientation = True
        self.lam_orientation = 2.0
        self.orientation_tolerance = np.radians(5.0)
        speed = np.linalg.norm(self.vcontact)
        self.hit_direction = self.vcontact / speed

        # self.Wtask = np.diag( 
        #     [2.5, 2.5, 2.5, 1.0, 1.0, 1.0] + [7.5, 7.5, 7.5, 3.0, 3.0, 3.0]  # CHECK
        #     )

        # # Joint velocity costs (follows same order as active joints): 
        # # Want to discourage leaning and bending and prefer arm motion 
        # self.joint_cost = np.array(
        #     [1.0, 100.0, 100.0] + [1.0] * 14
        # )

        # self.joint_cost[self.activenames.index('left_wrist_pitch_joint')] = 5.0 # discourage left wrist pitch
        # self.joint_cost[self.activenames.index('right_wrist_roll_joint')] = 5.0
        # self.joint_cost[self.activenames.index('right_wrist_pitch_joint')] = 5.0

        
        # self.mobility = np.diag (1.0 / self.joint_cost)

        # ---- Secondary task - keeps all joint angles centered --------------
        # qmin_active = self.qmin[self.activeindex]
        # qmax_active = self.qmax[self.activeindex]

        # # Ideal upper and lower bounds for joint angles
        # preferred_lower = np.radians(-90.0)
        # preferred_upper = np.radians(90.0)

        # margin = np.radians(2.0)
        # self.qpreferred_min = np.maximum(qmin_active + margin, preferred_lower)
        # self.qpreferred_max = np.minimum(qmax_active - margin, preferred_upper)

        # # Per-joint preferred ranges for secondary task 
        # preferred_ranges = {
        #     'waist_roll_joint':           (-15.0, 15.0),
        #     'right_shoulder_pitch_joint': (-70.0, 70.0),
        #     'right_shoulder_roll_joint':  (-45.0, 45.0),
        #     'right_shoulder_yaw_joint':   (-70.0, 70.0),

        #     'right_wrist_roll_joint':     (-25.0, 25.0),
        #     'right_wrist_pitch_joint':    (-30.0, 30.0),
        #     'right_wrist_yaw_joint':      (-45.0, 45.0),
        # }

        # for name, (lower, upper) in preferred_ranges.items():
        #     i = self.activenames.index(name)
        #     self.qpreferred_min[i] = max(self.qpreferred_min[i], np.radians(lower))
        #     self.qpreferred_max[i] = min(self.qpreferred_max[i], np.radians(upper))

        # self.qcenter = 0.5 * (self.qpreferred_min + self.qpreferred_max)
        # self.qhalfwidth = 0.5 * (self.qpreferred_max - self.qpreferred_min)
        # self.lam_secondary = 0.3
        # --------------------------------------------------------------------

        # self.qfinish = None

        # Debugger for checking if desired contact point + velo hit (delete afterwards)
        self.contact_checked = False
        self.contact_position_tolerance = 0.01    # 1 cm
        self.contact_velocity_tolerance = 0.02    # 0.02 m/s
        self.grip_position_tolerance = 0.01
        self.grip_orientation_tolerance = np.radians(5.0)
        self.last_limit_warning = -np.inf
        

        # log info about chosen contact point and velo
        self.get_logger().info(
            "Contact point [pelvis, m]: "
            + np.array2string(self.pcontact, precision=3)
        )
        
        self.get_logger().info(
            "Contact velocity [pelvis, m/s]: "
            + np.array2string(self.vcontact, precision=3)
        )

        ##############################################################
        # SETUP THE LOGISTICS OF THE NODE.

        # Add the publisher to send joint commands.
        self.pubjoint = self.create_publisher(
            JointState, '/joint_states', 10
        )

        # Desired contact location, displayed in RViz.
        self.pubcontact = self.create_publisher(
            Marker, '/contact_target', 10
        )

        # Wait for a subscriber inside update(), so initialization
        # does not block ROS callbacks.
        self.started = False

        self.get_logger().info(
            "Waiting for a /joint_states subscriber..."
        )

        # Set up the timer to update at 100 Hz, with (t=0)) occuring in
        # the first update cycle (dt) from now.
        self.dt = 0.01                      # 100Hz
        self.t = -self.dt                   # Seconds since start
        self.now = self.get_clock().now()   # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info(
            "Running with dt of %f seconds (%fHz)"
            % (self.dt, 1/self.dt)
        )

    # Shutdown.
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.cancel()
        self.destroy_timer(self.timer)
        self.destroy_node()

    def both_fkin(self, qa): 
        '''
        Helper function
        The contact point on the bat is modeled as a prismatic joint, however we do not want 
        that joint to be moved during inverse kinematics so it must be removed from Jacobian
        '''
        # Right arm chain
        qr = np.concatenate((qa[self.rightcolumns], np.array([self.contact_distance])))
        pR, RR, JvR, JwR = self.rightchain.fkin(qr)

        # Left arm chain
        ql = qa[self.leftcolumns]
        pL, RL, JvL, JwL = self.leftchain.fkin(ql)

        JR = np.zeros((6, 17))
        JL = np.zeros((6, 17))

        # Remove slider column from right chain
        JR[:, self.rightcolumns] = np.vstack((JvR[:, :10], JwR[:, :10]))

        JL[:, self.leftcolumns] = np.vstack((JvL, JwL))
        
        return pR, RR, JR, pL, RL, JL 

    def solve_ik(self, J, xr, qa):
        '''
        Helper function to resolve damped IK when a bound is reached
        '''
        lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
        upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

        qdot = np.zeros(len(qa))
        free = np.ones(len(qa), dtype=bool)
        limited = False

        for _ in range(len(qa) + 1):
            if not np.any(free):
                break

            Jfree = J[:, free]
            remaining = xr - J[:, ~free] @ qdot[~free]
            A = Jfree @ Jfree.T + self.gamma**2 * np.eye(len(xr))
            qdot[free] = Jfree.T @ np.linalg.solve(A, remaining)

            violation = np.maximum(lower - qdot, qdot - upper)
            violation[~free] = -np.inf
            i = int(np.argmax(violation))

            if violation[i] <= 1e-10:
                break

            qdot[i] = np.clip(qdot[i], lower[i], upper[i])
            free[i] = False
            limited = True

        # Remove floating-point overshoot at a bound
        return np.clip(qdot, lower, upper), limited

    def add_orientation(self, J, JR, RR, qa, qdot, t):
        '''
        Helper function to compute orientation correction while preserving existing task velocity
        '''
        bat_axis = RR[:, 2]
        error = self.hit_direction @ bat_axis

        Jorientation = np.cross(bat_axis, self.hit_direction) @ JR[3:]

        # Activate smoothly during the ready-to-contact motion.
        ramp, _ = goto5(np.clip(t, 0.0, self.Tcontact), self.Tcontact, 0.0, 1.0)
        desired_rate = -self.lam_orientation * float(ramp) * error

        lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
        upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

        # Use joints with room to change velocity in either direction
        free = (qdot > lower + 1e-8) & (qdot < upper - 1e-8)

        if not np.any(free):
            return qdot

        # Null space of the primary task using the available joints
        Jfree = J[:, free]
        N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree

        direction = N @ Jorientation[free]
        denominator = Jorientation[free] @ direction

        # No useful orientation motion is available in this null space
        if denominator <= 1e-10:
            return qdot

        # Account for orientation motion already supplied by the primary task
        remaining_rate = desired_rate - Jorientation @ qdot

        correction = np.zeros(len(qa))
        correction[free] = direction * remaining_rate / denominator

        # Scale only the correction to respect the remaining joint bounds
        fraction = 1.0
        for i in range(len(qa)):
            if correction[i] > 0.0:
                fraction = min(fraction, (upper[i] - qdot[i]) / correction[i])
            elif correction[i] < 0.0:
                fraction = min(fraction, (lower[i] - qdot[i]) / correction[i])

        fraction = np.clip(fraction, 0.0, 1.0)

        if fraction < 1.0:
            fraction *= 0.99

        return qdot + fraction * correction

    
    def publish_contact_target(self):
        '''
        Helper function to display the desired bat contact location
        '''
        marker = Marker()

        marker.header.stamp = self.now.to_msg()
        marker.header.frame_id = 'pelvis'

        marker.ns = 'contact_target'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = float(self.pcontact[0])
        marker.pose.position.y = float(self.pcontact[1])
        marker.pose.position.z = float(self.pcontact[2])
        marker.pose.orientation.w = 1.0

        # Sphere diameter: 4 cm.
        marker.scale.x = 0.04
        marker.scale.y = 0.04
        marker.scale.z = 0.04

        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        self.pubcontact.publish(marker)
    
    def check_contact(self, pR, RR, JR, qadot, grip_error, angle_error, t):
        '''
        Helper function to report contact using the current kinematics and commanded velocity
        '''
        self.contact_checked = True
        vactual = JR[:3] @ qadot
        position_error = np.linalg.norm(pR - self.pcontact)
        velocity_error = np.linalg.norm(vactual - self.vcontact)

        success = (position_error <= self.contact_position_tolerance
                   and velocity_error <= self.contact_velocity_tolerance
                   and np.linalg.norm(grip_error) <= self.grip_position_tolerance
                   and angle_error <= self.grip_orientation_tolerance
                   and abs(t - self.Tcontact) <= 0.5 * self.dt)

        
        result = 'SUCCESS' if success else 'FAILURE'
        self.get_logger().info(f'CONTACT {result}: position error={1000*position_error:.2f} mm, velocity error={velocity_error:.4f} m/s')
        self.get_logger().info(f'Grip error={1000*np.linalg.norm(grip_error):.2f} mm, relative orientation error={np.degrees(angle_error):.2f} deg')
        self.get_logger().info('Actual velocity: ' + np.array2string(vactual, precision=4))
        self.get_logger().info('Desired velocity: ' + np.array2string(self.vcontact, precision=4))

        # Zero deviation means the shaft is perpendicular to the hit direction
        bat_axis = RR[:, 2]
        cosine = np.clip(self.hit_direction @ bat_axis, -1.0, 1.0)
        deviation = np.arcsin(abs(cosine))

        orientation_success = deviation <= self.orientation_tolerance
        orientation_result = 'SUCCESS' if orientation_success else 'FAILURE'
        self.get_logger().info(
            f'BAT ORIENTATION {orientation_result}: '
            f'deviation from perpendicular={np.degrees(deviation):.2f} deg'
        )

    def skew(self, v):
        x, y, z = v
        return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    
    def stop(self, reason):
        '''
        Finish without publishing an invalid command
        '''
        if not self.contact_checked:
            self.get_logger().error('CONTACT FAILURE: trajectory stopped before contact.')
            self.contact_checked = True
        self.get_logger().error(reason)
        if not self.future.done():
            self.future.set_result(reason)

    # Update - send a new joint command every time step.
    def update(self):
        # Do not advance the trajectory until the viewer is ready.
        if not self.started:
            if not self.count_subscribers('/joint_states'):
                return

            self.started = True
            self.get_logger().info("Starting trajectory")

        # Increment trajectory time explicitly to avoid system jitter.
        self.t = self.t + self.dt

        # Use the current ROS time for the message timestamp.
        self.now = self.get_clock().now()

        self.publish_contact_target()

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.
        
        # Define the phase boundaries.
        t1 = self.Tready
        t2 = t1 + self.Tcontact
        t3 = t2 + self.Tstop
        t4 = t3 + self.Thold

        if self.t > t4:
            if not self.future.done():
                self.future.set_result("Trajectory has ended")
            return

        if self.t < t1:
            # JOINT MOTION: Move from the initial configuration to the ready pose
            qc, qcdot = goto5(self.t, self.Tready, self.q0, self.qready)


        else:
            # cartesian swing
            t = self.t - t1
            zero = np.zeros(3)

            if self.t < t2: 
                # Phase 2 (ready --> contact)
                pd, vd = spline5(t, self.Tcontact, self.pstart, self.pcontact, zero, self.vcontact, zero, zero)
            elif self.t < t3:
                pd, vd = spline5(self.t - t2, self.Tstop, self.pcontact, self.pstop, self.vcontact, zero, zero, zero)
            else:
                pd = self.pstop.copy()
                vd = zero
            
            qa = self.qc[self.activeindex].copy()
            pR, RR, JR, pL, RL, JL = self.both_fkin(qa)

            # Left grip relative to right
            offset = RR @ self.left_offset
            grip_error = pR + offset - pL
            Rgrip_desired = RR @ self.Rgrip

            ##########################################################
            # INVERSE KINEMATICS
            
            # The grip target moves when the right arm moves
            Jgrip = JL[:3] - JR[:3] + self.skew(offset) @ JR[3:]
            Jrelative = JL[3:] - JR[3:]

            J = np.vstack((JR[:3], Jgrip, Jrelative))
            xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error, self.lam * eR(Rgrip_desired, RL)))

            qadot, limited = self.solve_ik(J, xr, qa)

            # Use remaining freedoms to make the shaft perpendicular to desired striking direction
            if self.use_orientation:
                qadot = self.add_orientation(J, JR, RR, qa, qadot, t)

            if limited and self.t - self.last_limit_warning >= 1.0:
                self.get_logger().warn('Physical joint limits are restricting IK; contact may be missed.')
                self.last_limit_warning = self.t

            if not self.contact_checked and t >= self.Tcontact - 1e-9:
                cosine = (np.trace(Rgrip_desired.T @ RL) - 1.0) / 2.0
                angle_error = np.arccos(np.clip(cosine, -1.0, 1.0))
                self.check_contact(pR, RR, JR, qadot, grip_error, angle_error, t)

            qc = self.qc.copy()
            qc[self.activeindex] = qa + self.dt * qadot

            qc[self.activeindex] = np.clip(qc[self.activeindex], self.qmin[self.activeindex], self.qmax[self.activeindex])
            qcdot = np.zeros(self.N)
            qcdot[self.activeindex] = (qc[self.activeindex] - qa) / self.dt


        # Keep the bat contact position fixed
        qc[self.sliderindex] = self.contact_distance
        qcdot[self.sliderindex] = 0.0

        # Check positions, velocities, and physical joint limits.

        ## DEBUGGER (delete afterwards) ####
        invalid = (~np.isfinite(qc) | ~np.isfinite(qcdot) | (qc < self.qmin) | (qc > self.qmax))

        if np.any(invalid):
            if not self.contact_checked:
                self.contact_checked = True
                self.get_logger().error("CONTACT FAILURE: trajectory stopped before contact.")

            self.get_logger().error(f"Invalid joint command at trajectory time {self.t:.3f} s")

            for i in np.flatnonzero(invalid):
                name = self.jointnames[i]

                # The virtual slider uses meters; robot joints use radians.
                if i == self.sliderindex:
                    previous = self.qc[i]
                    command = qc[i]
                    velocity = qcdot[i]
                    lower = self.qmin[i]
                    upper = self.qmax[i]

                    unit = "m"
                    velocity_unit = "m/s"

                else:
                    previous = np.degrees(self.qc[i])
                    command = np.degrees(qc[i])
                    velocity = np.degrees(qcdot[i])
                    lower = np.degrees(self.qmin[i])
                    upper = np.degrees(self.qmax[i])

                    unit = "deg"
                    velocity_unit = "deg/s"

                self.get_logger().error(
                    f"{name}: "
                    f"previous={previous:.3f} {unit}, "
                    f"command={command:.3f} {unit}, "
                    f"limits=[{lower:.3f}, {upper:.3f}] {unit}, "
                    f"velocity={velocity:.3f} {velocity_unit}"
                )

            if not self.future.done():
                self.future.set_result("Trajectory exceeded a joint limit or produced a nonfinite command" )
            
            return
            #######

        self.qc = qc.copy()

        ##############################################################
        # FINISH BY PUBLISHING THE DATA.

        header = Header(stamp=self.now.to_msg())

        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()
        ))


#
# Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    trajectory = None

    try:
        # Initialize the trajectory generator node.
        trajectory = TrajectoryNode('trajectory', future)

        # Keep running until interrupted or the trajectory completes.
        rclpy.spin_until_future_complete(trajectory, future)

        # Report the reason for shutting down.
        if future.done():
            trajectory.get_logger().info(
                "Stopping: " + future.result()
            )
        else:
            trajectory.get_logger().info(
                "Stopping: Interrupted"
            )

    except KeyboardInterrupt:
        pass

    finally:
        # Shutdown the node and ROS.
        if trajectory is not None:
            trajectory.shutdown()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()


# '''
# twohand_trajectory.py

# Two-handed contact trajectory.

# Node:    /trajectory
# Publish: /joint_states    sensor_msgs/JointState
#          /contact_target  visualization_msgs/Marker

# This publishes a kinematic animation for RViz.
# '''

# import rclpy
# import numpy as np
# import xml.etree.ElementTree as ET

# from asyncio import Future
# from pathlib import Path
# from rclpy.node import Node
# from sensor_msgs.msg import JointState
# from std_msgs.msg import Header
# from visualization_msgs.msg import Marker
# from ament_index_python.packages import get_package_share_directory

# from hw5code.KinematicChain import KinematicChain
# from utils.TransformHelpers import ep, eR
# from utils.TrajectoryUtils import goto5, spline5


# #
# # Trajectory Generator Node Class
# #
# class TrajectoryNode(Node):

#     # Initialization.
#     def __init__(self, name, future):
#         super().__init__(name)
#         self.future = future

#         ##############################################################
#         # INITIALIZE YOUR TRAJECTORY DATA!

#         packagepath = Path(get_package_share_directory('g1_baseball'))
#         self.declare_parameter('urdf_file', str(packagepath / 'urdf' / 'g1_baseball.urdf'))
#         robot = ET.parse(self.get_parameter('urdf_file').value).getroot()

#         joints = [joint for joint in robot.findall('joint') if joint.get('type') in ('revolute', 'continuous', 'prismatic')]
#         self.jointnames = [joint.get('name') for joint in joints]
#         self.N = len(self.jointnames)
#         self.jointindex = {name: i for i, name in enumerate(self.jointnames)}

#         self.contact_distance = 0.50
#         self.grip_spacing = 0.08
#         self.slidername = 'bat_tip_joint'
#         self.sliderindex = self.jointindex[self.slidername]
#         self.left_offset = np.array([0.0, 0.0, -self.contact_distance - self.grip_spacing])

#         waistnames = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
#         suffixes = ['shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint', 'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint']
#         rightnames = ['right_' + s for s in suffixes]
#         leftnames = ['left_' + s for s in suffixes]

#         self.activenames = waistnames + rightnames + leftnames
#         self.activeindex = np.array([self.jointindex[name] for name in self.activenames])
#         self.rightcolumns = np.arange(10)
#         self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])

#         self.rightchain = KinematicChain(self, 'pelvis', 'bat_tip', waistnames + rightnames + [self.slidername])
#         self.leftchain = KinematicChain(self, 'pelvis', 'left_grip', waistnames + leftnames)

#         # Physical position and velocity limits from the URDF.
#         self.qmin = np.full(self.N, -np.inf)
#         self.qmax = np.full(self.N, np.inf)
#         self.qspeed = np.full(self.N, np.inf)

#         for joint in joints:
#             i = self.jointindex[joint.get('name')]
#             limit = joint.find('limit')
#             if limit is None:
#                 continue
#             if joint.get('type') != 'continuous':
#                 self.qmin[i] = float(limit.get('lower'))
#                 self.qmax[i] = float(limit.get('upper'))
#             if limit.get('velocity') is not None:
#                 self.qspeed[i] = float(limit.get('velocity'))

#         # Initial joint configuration.
#         self.q0 = np.zeros(self.N)
#         self.q0[self.sliderindex] = self.contact_distance
#         self.qc = self.q0.copy()

#         # Ready configuration: waist, right arm, left arm.
#         self.qready = self.q0.copy()
#         self.qready[self.activeindex] = np.radians(np.array([
#             -30.0, 0.0, 0.0,
#             -5.671858, -8.240805, 17.358026, -29.334768, 11.225728, 31.608298, -24.248279,
#             -18.361127, -21.015172, -34.339709, 36.959159, 5.902497, -10.934463, 45.202838
#         ]))

#         for q in (self.q0, self.qready):
#             if np.any(q < self.qmin) or np.any(q > self.qmax):
#                 raise ValueError('Initial or ready configuration exceeds physical joint limits')

#         # Starting sweet spot and relative grip orientation.
#         pR, RR, _, pL, RL, _ = self.both_fkin(self.qready[self.activeindex])
#         self.pstart = pR.copy()
#         self.Rgrip = RR.T @ RL

#         grip_error = np.linalg.norm(pR + RR @ self.left_offset - pL)
#         if grip_error > 0.01:
#             raise ValueError(f'Ready pose does not close the two-hand grip: error = {1000*grip_error:.1f} mm')

#         # Desired contact position and velocity, both in pelvis coordinates.
#         # Velocity is the full vector, not just its magnitude.
#         self.pcontact = np.array([0.792, 0.1, 0.104])
#         self.vcontact = np.array([-0.01703, 0.13487, 0.06339])

#         # Phase durations.
#         self.Tready = 4.0
#         self.Tcontact = 5.0
#         self.Tstop = 1.0
#         self.Thold = 2.0

#         # Continue beyond contact while slowing to rest.
#         self.pstop = self.pcontact + 0.5 * self.Tstop * self.vcontact

#         # IK parameters. No prescribed orientation or secondary posture task.
#         self.lam = 20.0
#         self.gamma = 0.01

#         self.contact_checked = False
#         self.contact_position_tolerance = 0.01
#         self.contact_velocity_tolerance = 0.02
#         self.grip_position_tolerance = 0.01
#         self.grip_orientation_tolerance = np.radians(5.0)
#         self.last_limit_warning = -np.inf

#         ##############################################################
#         # SETUP THE LOGISTICS OF THE NODE.

#         self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
#         self.pubcontact = self.create_publisher(Marker, '/contact_target', 10)

#         self.started = False
#         self.dt = 0.01
#         self.step = 0
#         self.t = 0.0
#         self.now = self.get_clock().now()
#         self.timer = self.create_timer(self.dt, self.update)

#         self.get_logger().info('Waiting for a /joint_states subscriber...')
#         self.get_logger().info('Contact point [pelvis, m]: ' + np.array2string(self.pcontact, precision=4))
#         self.get_logger().info('Contact velocity [pelvis, m/s]: ' + np.array2string(self.vcontact, precision=4))

#     # Shutdown.
#     def shutdown(self):
#         self.timer.cancel()
#         self.destroy_timer(self.timer)
#         self.destroy_node()

#     # Evaluate both chains and embed their Jacobians in the active joint order.
#     def both_fkin(self, qa):
#         qr = np.concatenate((qa[self.rightcolumns], [self.contact_distance]))
#         pR, RR, JvR, JwR = self.rightchain.fkin(qr)
#         pL, RL, JvL, JwL = self.leftchain.fkin(qa[self.leftcolumns])

#         JR = np.zeros((6, len(self.activenames)))
#         JL = np.zeros((6, len(self.activenames)))
#         JR[:, self.rightcolumns] = np.vstack((JvR[:, :10], JwR[:, :10]))
#         JL[:, self.leftcolumns] = np.vstack((JvL, JwL))
#         return pR, RR, JR, pL, RL, JL

#     # Cross-product matrix: skew(v) @ w = v cross w.
#     def skew(self, v):
#         x, y, z = v
#         return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

#     # Damped IK, re-solving with remaining joints when a bound is reached.
#     def solve_ik(self, J, xr, qa):
#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

#         qdot = np.zeros(len(qa))
#         free = np.ones(len(qa), dtype=bool)
#         limited = False

#         for _ in range(len(qa) + 1):
#             if not np.any(free):
#                 break

#             Jfree = J[:, free]
#             remaining = xr - J[:, ~free] @ qdot[~free]
#             A = Jfree @ Jfree.T + self.gamma**2 * np.eye(len(xr))
#             qdot[free] = Jfree.T @ np.linalg.solve(A, remaining)

#             violation = np.maximum(lower - qdot, qdot - upper)
#             violation[~free] = -np.inf
#             i = int(np.argmax(violation))

#             if violation[i] <= 1e-10:
#                 break

#             qdot[i] = np.clip(qdot[i], lower[i], upper[i])
#             free[i] = False
#             limited = True

#         # Remove floating-point overshoot at a bound.
#         return np.clip(qdot, lower, upper), limited

#     # Display the desired contact location.
#     def publish_contact_target(self):
#         marker = Marker()
#         marker.header = Header(stamp=self.now.to_msg(), frame_id='pelvis')
#         marker.ns = 'contact_target'
#         marker.id = 0
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD
#         marker.pose.position.x = float(self.pcontact[0])
#         marker.pose.position.y = float(self.pcontact[1])
#         marker.pose.position.z = float(self.pcontact[2])
#         marker.pose.orientation.w = 1.0
#         marker.scale.x = marker.scale.y = marker.scale.z = 0.04
#         marker.color.r = 1.0
#         marker.color.a = 1.0
#         self.pubcontact.publish(marker)

#     # Report contact using the current kinematics and commanded velocity.
#     def check_contact(self, pR, JR, qadot, grip_error, angle_error, t):
#         self.contact_checked = True
#         vactual = JR[:3] @ qadot
#         position_error = np.linalg.norm(pR - self.pcontact)
#         velocity_error = np.linalg.norm(vactual - self.vcontact)

#         success = (position_error <= self.contact_position_tolerance
#                    and velocity_error <= self.contact_velocity_tolerance
#                    and np.linalg.norm(grip_error) <= self.grip_position_tolerance
#                    and angle_error <= self.grip_orientation_tolerance
#                    and abs(t - self.Tcontact) <= 0.5 * self.dt)

#         result = 'SUCCESS' if success else 'FAILURE'
#         self.get_logger().info(f'CONTACT {result}: position error={1000*position_error:.2f} mm, velocity error={velocity_error:.4f} m/s')
#         self.get_logger().info(f'Grip error={1000*np.linalg.norm(grip_error):.2f} mm, relative orientation error={np.degrees(angle_error):.2f} deg')
#         self.get_logger().info('Actual velocity: ' + np.array2string(vactual, precision=4))
#         self.get_logger().info('Desired velocity: ' + np.array2string(self.vcontact, precision=4))

#     # Finish without publishing an invalid command.
#     def stop(self, reason):
#         if not self.contact_checked:
#             self.get_logger().error('CONTACT FAILURE: trajectory stopped before contact.')
#             self.contact_checked = True
#         self.get_logger().error(reason)
#         if not self.future.done():
#             self.future.set_result(reason)

#     # Update - send a new joint command every time step.
#     def update(self):
#         if self.future.done():
#             return

#         if not self.started:
#             if not self.count_subscribers('/joint_states'):
#                 return
#             self.started = True
#             self.get_logger().info('Starting trajectory')

#         self.t = self.step * self.dt
#         self.step += 1
#         self.now = self.get_clock().now()
#         self.publish_contact_target()

#         ##############################################################
#         # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

#         t1 = self.Tready
#         t2 = t1 + self.Tcontact
#         t3 = t2 + self.Tstop
#         t4 = t3 + self.Thold

#         if self.t > t4:
#             self.future.set_result('Trajectory has ended')
#             return

#         if self.t < t1:
#             # JOINT MOTION: initial configuration --> ready pose.
#             qc, qcdot = goto5(self.t, self.Tready, self.q0, self.qready)

#         else:
#             # CARTESIAN MOTION: move only the sweet spot to contact.
#             t = self.t - t1
#             zero = np.zeros(3)

#             if self.t < t2:
#                 pd, vd = spline5(t, self.Tcontact, self.pstart, self.pcontact, zero, self.vcontact, zero, zero)
#             elif self.t < t3:
#                 pd, vd = spline5(self.t - t2, self.Tstop, self.pcontact, self.pstop, self.vcontact, zero, zero, zero)
#             else:
#                 pd = self.pstop.copy()
#                 vd = zero

#             qa = self.qc[self.activeindex].copy()
#             pR, RR, JR, pL, RL, JL = self.both_fkin(qa)

#             # Keep the left hand attached to the actual moving bat.
#             offset = RR @ self.left_offset
#             grip_error = pR + offset - pL
#             Rgrip_desired = RR @ self.Rgrip

#             # The grip target moves when the right arm moves.
#             Jgrip = JL[:3] - JR[:3] + self.skew(offset) @ JR[3:]
#             Jrelative = JL[3:] - JR[3:]

#             J = np.vstack((JR[:3], Jgrip, Jrelative))
#             xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error, self.lam * eR(Rgrip_desired, RL)))

#             if not np.all(np.isfinite(J)) or not np.all(np.isfinite(xr)):
#                 self.stop('Nonfinite inverse-kinematics input')
#                 return

#             qadot, limited = self.solve_ik(J, xr, qa)

#             if limited and self.t - self.last_limit_warning >= 1.0:
#                 self.get_logger().warn('Physical joint limits are restricting IK; contact may be missed.')
#                 self.last_limit_warning = self.t

#             if not self.contact_checked and t >= self.Tcontact - 1e-9:
#                 cosine = (np.trace(Rgrip_desired.T @ RL) - 1.0) / 2.0
#                 angle_error = np.arccos(np.clip(cosine, -1.0, 1.0))
#                 self.check_contact(pR, JR, qadot, grip_error, angle_error, t)

#             qc = self.qc.copy()
#             qc[self.activeindex] = qa + self.dt * qadot

#             # Roundoff only; physical limits are already included in IK.
#             qc[self.activeindex] = np.clip(qc[self.activeindex], self.qmin[self.activeindex], self.qmax[self.activeindex])
#             qcdot = np.zeros(self.N)
#             qcdot[self.activeindex] = (qc[self.activeindex] - qa) / self.dt

#         qc[self.sliderindex] = self.contact_distance
#         qcdot[self.sliderindex] = 0.0

#         invalid = ~np.isfinite(qc) | ~np.isfinite(qcdot) | (qc < self.qmin) | (qc > self.qmax)
#         if np.any(invalid):
#             for i in np.flatnonzero(invalid):
#                 self.get_logger().error(f'Invalid command for {self.jointnames[i]}: position={qc[i]}, velocity={qcdot[i]}')
#             self.stop('Trajectory exceeded a physical joint limit or produced a nonfinite command')
#             return

#         self.qc = qc.copy()

#         ##############################################################
#         # FINISH BY PUBLISHING THE DATA.

#         header = Header(stamp=self.now.to_msg(), frame_id='pelvis')
#         self.pubjoint.publish(JointState(header=header, name=self.jointnames, position=qc.tolist(), velocity=qcdot.tolist()))


# #
# # Main Code
# #
# def main(args=None):
#     rclpy.init(args=args)
#     future = Future()
#     trajectory = None

#     try:
#         trajectory = TrajectoryNode('trajectory', future)
#         rclpy.spin_until_future_complete(trajectory, future)
#         reason = future.result() if future.done() else 'Interrupted'
#         trajectory.get_logger().info('Stopping: ' + reason)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         if trajectory is not None:
#             trajectory.shutdown()
#         if rclpy.ok():
#             rclpy.shutdown()


# if __name__ == '__main__':
#     main()
