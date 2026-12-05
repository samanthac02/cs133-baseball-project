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
# and a shutdown() method to stop the timer
#
# Arguments are the node name and a future object
#
class TrajectoryNode(Node):

    # Initialization
    def __init__(self, name, future):
        # Initialize the node and store the future object
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Find the installed package and robot description
        packagepath = Path(get_package_share_directory('g1_baseball'))

        self.declare_parameter('urdf_file', str(packagepath / 'urdf' / 'g1_baseball.urdf'))

        urdf_file = self.get_parameter('urdf_file').value
        robot = ET.parse(urdf_file).getroot()

        # Define the list of movable joints from the URDF
        joints = [
            joint for joint in robot.findall('joint')
            if joint.get('type') in ('revolute', 'continuous', 'prismatic')
        ]

        self.jointnames = [joint.get('name') for joint in joints]
        self.N = len(self.jointnames)

        # Map a joint name to its index in the joint vector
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

        # Active joints in the pelvis-to-bat kinematic chain
        self.activenames = waistnames + rightnames + leftnames

        self.activeindex = np.array([self.jointindex[name] for name in self.activenames])

        self.rightcolumns = np.arange(10)
        self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])
        
        self.elbowcolumns = np.array([self.activenames.index('right_elbow_joint'), self.activenames.index('left_elbow_joint')])

        self.rightchain = KinematicChain(self, 'pelvis', 'bat_tip', waistnames + rightnames + [self.slidername])
        self.leftchain = KinematicChain(self, 'pelvis', 'left_grip', waistnames + leftnames)
        self.torsochain = KinematicChain(self, 'pelvis', 'torso_link', waistnames)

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


        # Ready configuration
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

        # Compute the matched starting pose for the Cartesian swing
        self.qa_ready = self.qready[self.activeindex].copy()
        pR, RR, _, _, RL, _ = self.both_fkin(self.qa_ready)

        self.pstart = pR.copy()
        self.Rgrip = RR.T @ RL

        # Changeable parameters (will be replaced with baseball)
        self.pcontact = np.array([0.792, 0.4, 0.104])
        self.vcontact = np.array([-0.01703, 0.13487, 0.06339])
        
        # Phase durations
        self.Tready = 4.0
        self.Tcontact = 3.3
        self.Tstop = 1.0
        self.Thold = 2.0

        # Grip correction and joint reference tracking
        self.lam = 20.0
        self.lam_joint = 5.0
        self.gamma = 0.01
        self.lam_hand = 3.0
        self.lam_orientation = 2.0

        # Use one mapped intermediate pose to retain the existing swing shape
        self.use_swing_waypoint = True
        self.Twaypoint = 0.35 * self.Tcontact
        self.lam_flatten = 6.0
        self.plan_iterations = 300
        self.plan_position_tolerance = 0.001
        self.plan_grip_tolerance = 0.0001
        self.planned = False
        self.stop_initialized = False

        # Cartesian guide used only while planning the joint reference
        self.sweep_direction = 1.0
        self.radius_start = np.linalg.norm(self.pstart[:2])
        self.radius_contact = np.linalg.norm(self.pcontact[:2])
        self.polar_guide = min(self.radius_start, self.radius_contact) > 1e-6
        self.Tradius = 0.35 * self.Tcontact

        if not np.all(np.isfinite(self.pcontact)) or not np.all(np.isfinite(self.vcontact)):
            raise ValueError('Contact position and velocity must be finite')

        if self.polar_guide:
            self.angle_start = np.arctan2(self.pstart[1], self.pstart[0])
            contact_angle = np.arctan2(self.pcontact[1], self.pcontact[0])
            travel = (self.sweep_direction * (contact_angle - self.angle_start)) % (2.0 * np.pi)
            self.angle_contact = self.angle_start + self.sweep_direction * travel
            radial = self.pcontact[:2] / self.radius_contact
            tangent = np.array([-radial[1], radial[0]])
            self.radius_velocity_contact = radial @ self.vcontact[:2]
            angular_speed = self.sweep_direction * (tangent @ self.vcontact[:2]) / self.radius_contact
            self.angle_velocity_contact = self.sweep_direction * np.clip(angular_speed, 0.0, 2.5 * travel / self.Tcontact)

        # Choose a horizontal shaft direction perpendicular to the strike
        speed = np.linalg.norm(self.vcontact)
        direction = self.vcontact if speed > 1e-8 else self.pcontact - self.pstart
        if np.linalg.norm(direction) < 1e-8:
            direction = np.array([1.0, 0.0, 0.0])
        self.hit_direction = direction / np.linalg.norm(direction)
        self.shaft_contact = np.cross(self.hit_direction, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(self.shaft_contact) < 1e-8:
            self.shaft_contact = np.array([1.0, 0.0, 0.0])
        self.shaft_contact /= np.linalg.norm(self.shaft_contact)
        hready = pR - RR @ np.array([0.0, 0.0, self.contact_distance])
        if self.shaft_contact @ (self.pcontact - hready) < 0.0:
            self.shaft_contact *= -1.0
        # Flatten in the loaded direction before sweeping toward contact
        self.shaft_flat = RR[:, 2].copy()
        self.shaft_flat[2] = 0.0
        if np.linalg.norm(self.shaft_flat) < 0.1:
            self.shaft_flat = self.shaft_contact.copy()
        self.shaft_flat /= np.linalg.norm(self.shaft_flat)

        # Retain the chest preference when mapping the Cartesian guide
        pbody, Rbody, _, _ = self.torsochain.fkin(self.qa_ready[:3])
        self.hready_body = Rbody.T @ (hready - pbody)
        self.hchest_body = self.hready_body.copy()
        self.hchest_body[0] = max(self.hchest_body[0], 0.32)
        self.hchest_body[2] = max(self.hchest_body[2], 0.20)
        self.Tchest = 0.25 * self.Tcontact
        self.Thandoff_start = 0.35 * self.Tcontact
        self.Thandoff_end = 0.70 * self.Tcontact

        # Contact diagnostics
        self.contact_checked = False
        self.contact_position_tolerance = 0.01
        self.contact_velocity_tolerance = 0.02
        self.grip_position_tolerance = 0.01
        self.grip_orientation_tolerance = np.radians(5.0)
        self.orientation_tolerance = np.radians(5.0)
        self.last_limit_warning = -np.inf
        self.get_logger().info('Contact point [pelvis, m]: ' + np.array2string(self.pcontact, precision=3))
        self.get_logger().info('Contact velocity [pelvis, m/s]: ' + np.array2string(self.vcontact, precision=3))

        ##############################################################
        # SETUP THE LOGISTICS OF THE NODE

        # Add the publisher to send joint commands
        self.pubjoint = self.create_publisher(
            JointState, '/joint_states', 10
        )

        # Desired contact location, displayed in RViz
        self.pubcontact = self.create_publisher(
            Marker, '/contact_target', 10
        )

        # Wait for a subscriber inside update(), so initialization
        # does not block ROS callbacks
        self.started = False

        self.get_logger().info(
            "Waiting for a /joint_states subscriber..."
        )

        # Set up the timer to update at 100 Hz, with (t=0)) occuring in
        # the first update cycle (dt) from now
        self.dt = 0.01                      # 100Hz
        self.t = -self.dt                   # Seconds since start
        self.now = self.get_clock().now()   # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info(
            "Running with dt of %f seconds (%fHz)"
            % (self.dt, 1/self.dt)
        )

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node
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
       
    def grip_task(self, qa):
        # Both hands follow the same rigid bat
        pR, RR, JR, pL, RL, JL = self.both_fkin(qa)
        offset = RR @ self.left_offset
        grip_error = pR + offset - pL
        Rdesired = RR @ self.Rgrip
        Jposition = JL[:3] - JR[:3] + self.skew(offset) @ JR[3:]
        Jrotation = JL[3:] - JR[3:]
        J = np.vstack((Jposition, Jrotation))
        xr = self.lam * np.concatenate((grip_error, eR(Rdesired, RL)))
        return J, xr, pR, RR, JR, grip_error, Rdesired, RL

    def velocity_bounds(self, qa):
        lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
        upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])
        return lower, upper

    def solve_ik(self, J, xr, qa):
        # Solve the primary grip task and fix any joints that exceed a bound
        lower, upper = self.velocity_bounds(qa)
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

        return np.clip(qdot, lower, upper), limited

    def add_task(self, Jprimary, Jsecondary, desired, qa, qdot):
        # Add a lower priority task without changing the achieved primary velocity
        lower, upper = self.velocity_bounds(qa)
        qdot = qdot.copy()
        free = np.ones(len(qa), dtype=bool)
        limited = False

        for _ in range(len(qa) + 1):
            if not np.any(free):
                break
            Jfree = Jprimary[:, free]
            N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree
            projected = Jsecondary[:, free] @ N
            A = projected @ projected.T + self.gamma**2 * np.eye(len(desired))
            correction = np.zeros(len(qa))
            correction[free] = N @ projected.T @ np.linalg.solve(A, desired - Jsecondary @ qdot)
            if np.linalg.norm(correction) < 1e-10:
                break

            fractions = np.full(len(qa), np.inf)
            positive = correction > 1e-12
            negative = correction < -1e-12
            fractions[positive] = (upper[positive] - qdot[positive]) / correction[positive]
            fractions[negative] = (lower[negative] - qdot[negative]) / correction[negative]
            fraction = float(np.clip(np.min(fractions), 0.0, 1.0))
            qdot += fraction * correction
            if fraction >= 1.0 - 1e-10:
                break

            # Continue using other joints after the first joint reaches its bound
            free[fractions <= fraction + 1e-9] = False
            limited = True

        return np.clip(qdot, lower, upper), limited

    def sweetspot_reference(self, t):
        # This Cartesian reference is used for planning only
        t = float(np.clip(t, 0.0, self.Tcontact))
        if not self.polar_guide:
            zero = np.zeros(3)
            return spline5(t, self.Tcontact, self.pstart, self.pcontact, zero, self.vcontact, zero, zero)

        angle, angledot = spline5(t, self.Tcontact, self.angle_start, self.angle_contact, 0.0, self.angle_velocity_contact, 0.0, 0.0)
        if t < self.Tradius:
            radius, radiusdot = self.radius_start, 0.0
        else:
            radius, radiusdot = spline5(t - self.Tradius, self.Tcontact - self.Tradius, self.radius_start, self.radius_contact, 0.0, self.radius_velocity_contact, 0.0, 0.0)
        height, heightdot = spline5(t, self.Tcontact, self.pstart[2], self.pcontact[2], 0.0, self.vcontact[2], 0.0, 0.0)
        c, s = np.cos(float(angle)), np.sin(float(angle))
        pd = np.array([radius * c, radius * s, height])
        vd = np.array([radiusdot * c - radius * s * angledot, radiusdot * s + radius * c * angledot, heightdot])
        return pd, vd

    def planning_posture(self, Jprimary, qa, qdot, t, pR, RR, JR):
        # Shape the mapped configuration while preserving grip and sweet spot velocity
        hbody, hbodydot = goto5(np.clip(t, 0.0, self.Tchest), self.Tchest, self.hready_body, self.hchest_body)
        pbody, Rbody, Jvbody, Jwbody = self.torsochain.fkin(qa[:3])
        target_offset = Rbody @ hbody
        bat_offset = RR @ np.array([0.0, 0.0, self.contact_distance])
        h = pR - bat_offset
        Jhand = JR[:3] + self.skew(bat_offset) @ JR[3:]
        Jtarget = np.zeros((3, len(qa)))
        Jtarget[:, :3] = Jvbody - self.skew(target_offset) @ Jwbody
        hand_rate = Rbody @ hbodydot + self.lam_hand * (pbody + target_offset - h)
        E = RR[:, :2]
        Jshaft = E.T @ JR[3:]
        shaft_rate = E.T @ (self.lam_orientation * np.cross(RR[:, 2], self.shaft_contact))
        blend, _ = goto5(np.clip(t - self.Thandoff_start, 0.0, self.Thandoff_end - self.Thandoff_start), self.Thandoff_end - self.Thandoff_start, 0.0, 1.0)
        blend = float(blend)
        J = np.vstack(((1.0 - blend) * (Jhand - Jtarget) / self.contact_distance, blend * Jshaft))
        xr = np.concatenate(((1.0 - blend) * hand_rate / self.contact_distance, blend * shaft_rate))
        return self.add_task(Jprimary, J, xr, qa, qdot)[0]

    def planning_command(self, qa, pd, vd, t):
        Jg, grip_rate, pR, RR, JR, _, _, _ = self.grip_task(qa)
        qdot, _ = self.solve_ik(Jg, grip_rate, qa)

        if self.use_swing_waypoint and t <= self.Twaypoint:
            # Keep the hands near their loaded position while the shaft flattens
            pbody, Rbody, Jvbody, Jwbody = self.torsochain.fkin(qa[:3])
            target_offset = Rbody @ self.hready_body
            bat_offset = RR @ np.array([0.0, 0.0, self.contact_distance])
            h = pR - bat_offset
            Jhand = JR[:3] + self.skew(bat_offset) @ JR[3:]
            Jtarget = np.zeros((3, len(qa)))
            Jtarget[:, :3] = Jvbody - self.skew(target_offset) @ Jwbody
            Jhand_relative = Jhand - Jtarget
            hand_rate = self.lam_hand * (pbody + target_offset - h)
            qdot, _ = self.add_task(Jg, Jhand_relative, hand_rate, qa, qdot)

            # Shaft tilt is free to move the sweet spot during this early stage
            E = RR[:, :2]
            Jshaft = E.T @ JR[3:]
            shaft_rate = E.T @ (self.lam_flatten * np.cross(RR[:, 2], self.shaft_flat))
            Jprimary = np.vstack((Jg, Jhand_relative))
            return self.add_task(Jprimary, Jshaft, shaft_rate, qa, qdot)[0]

        qdot, _ = self.add_task(Jg, JR[:3], vd + self.lam * (pd - pR), qa, qdot)
        return self.planning_posture(np.vstack((Jg, JR[:3])), qa, qdot, t, pR, RR, JR)

    def plan_swing(self):
        # Map the existing sweep to a consistent sequence of joint configurations
        self.get_logger().info('Planning grip-preserving contact joint spline')
        qa = self.qa_ready.copy()
        self.qwaypoint = qa.copy()
        self.qdotwaypoint = np.zeros(len(qa))
        last_valid = qa.copy()
        last_velocity = np.zeros(len(qa))
        candidates = [qa.copy()]
        count = int(np.ceil(self.Tcontact / self.dt))

        for k in range(count):
            t = k * self.dt
            step = min(self.dt, self.Tcontact - t)
            pd, vd = self.sweetspot_reference(t)
            qdot = self.planning_command(qa, pd, vd, t)
            qa = np.clip(qa + step * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])

            if self.valid_grip_candidate(qa):
                candidates.append(qa.copy())
                last_valid, last_velocity = qa.copy(), qdot.copy()

            if t < self.Twaypoint <= t + step + 1e-9:
                self.qwaypoint = last_valid.copy()
                self.qdotwaypoint = last_velocity.copy()

        # Refine the endpoint with a fixed iteration budget even for unreachable targets
        for _ in range(self.plan_iterations):
            Jg, _, pR, RR, JR, grip_error, Rdesired, RL = self.grip_task(qa)
            position_error = np.linalg.norm(self.pcontact - pR)
            rotation_error = np.linalg.norm(eR(Rdesired, RL))
            grip_ok = np.linalg.norm(grip_error) <= self.plan_grip_tolerance and rotation_error <= 0.001

            if self.valid_grip_candidate(qa):
                candidates.append(qa.copy())

            shaft_error = np.arccos(np.clip(RR[:, 2] @ self.shaft_contact, -1.0, 1.0))
            if grip_ok and position_error <= self.plan_position_tolerance and shaft_error <= np.radians(1.0):
                break

            qdot = self.planning_command(qa, self.pcontact, np.zeros(3), self.Tcontact)
            qa = np.clip(qa + self.dt * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])

        # Keep the closest valid candidate from the entire search
        self.qcontact = self.qa_ready.copy()
        best_error = np.inf
        best_shaft_error = np.inf

        for candidate in candidates:
            if not self.valid_grip_candidate(candidate):
                continue

            pR, RR, _, _, _, _ = self.both_fkin(candidate)
            error = np.linalg.norm(pR - self.pcontact)
            shaft_error = np.arccos(np.clip(RR[:, 2] @ self.shaft_contact, -1.0, 1.0))
            better = error < best_error

            if max(error, best_error) <= self.plan_position_tolerance:
                better = shaft_error < best_shaft_error

            if better:
                self.qcontact, best_error = candidate.copy(), error
                best_shaft_error = shaft_error

        if not np.isfinite(best_error):
            self.get_logger().warn('No valid improved endpoint found; executing the ready-endpoint fallback with grip correction')

        Jg, _, pR, RR, JR, grip_error, Rdesired, RL = self.grip_task(self.qcontact)

        # Contact velocity is tangent to the two-hand grip constraint
        self.qdotcontact, _ = self.solve_ik(Jg, np.zeros(6), self.qcontact)
        self.qdotcontact, _ = self.add_task(Jg, JR[:3], self.vcontact, self.qcontact, self.qdotcontact)

        self.get_logger().info(f'Planned contact position error={1000*np.linalg.norm(pR - self.pcontact):.2f} mm')
        self.get_logger().info('Planned contact velocity: ' + np.array2string(JR[:3] @ self.qdotcontact, precision=4))

        if np.linalg.norm(pR - self.pcontact) > self.contact_position_tolerance:
            self.get_logger().warn('Target was not reached by the local planner; executing the best grip-preserving endpoint found')

        self.planned = True

    def contact_reference(self, t):
        t = float(np.clip(t, 0.0, self.Tcontact))
        zero = np.zeros(len(self.qa_ready))
        if not self.use_swing_waypoint:
            return spline5(t, self.Tcontact, self.qa_ready, self.qcontact, zero, self.qdotcontact, zero, zero)
        if t < self.Twaypoint:
            return spline5(t, self.Twaypoint, self.qa_ready, self.qwaypoint, zero, self.qdotwaypoint, zero, zero)
        return spline5(t - self.Twaypoint, self.Tcontact - self.Twaypoint, self.qwaypoint, self.qcontact, self.qdotwaypoint, self.qdotcontact, zero, zero)

    def initialize_stop(self, qa, qdot):
        # Start the stop from the actual contact position and incoming velocity
        self.qstop_start = qa.copy()
        self.qstop_velocity = qdot.copy()
        self.stop_initialized = True
        endpoint = qa + 0.5 * self.Tstop * qdot
        if np.any(endpoint < self.qmin[self.activeindex]) or np.any(endpoint > self.qmax[self.activeindex]):
            self.get_logger().warn('Nominal stop extends beyond a joint limit; bounded grip-first tracking will restrict the motion')

    def stopping_reference(self, t):
        # Integrate the contact joint velocity with a smooth decrease to zero
        u = float(np.clip(t / self.Tstop, 0.0, 1.0))
        qref = self.qstop_start + self.Tstop * self.qstop_velocity * (u - u**3 + 0.5 * u**4)
        qrefdot = self.qstop_velocity * (1.0 - 3.0 * u**2 + 2.0 * u**3)
        return qref, qrefdot

    def track_joint_reference(self, qa, qref, reference_velocity):
        # Primary task keeps the hands attached and secondary task follows the joints
        Jg, grip_rate, _, _, _, _, _, _ = self.grip_task(qa)
        qdot, limited = self.solve_ik(Jg, grip_rate, qa)
        preferred = reference_velocity + self.lam_joint * (qref - qa)
        qdot, secondary_limited = self.add_task(Jg, np.eye(len(qa)), preferred, qa, qdot)
        return qdot, limited or secondary_limited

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

        # Sphere diameter: 4 cm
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

        # Check the complete shaft direction, including its selected sign
        cosine = np.clip(self.shaft_contact @ RR[:, 2], -1.0, 1.0)
        shaft_error = np.arccos(cosine)

        shaft_result = 'SUCCESS' if shaft_error <= self.orientation_tolerance else 'FAILURE'

        self.get_logger().info(
            f'SHAFT DIRECTION {shaft_result}: '
            f'error={np.degrees(shaft_error):.2f} deg'
        )

    def valid_grip_candidate(self, qa):
        if not np.all(np.isfinite(qa)):
            return False
        if np.any(qa < self.qmin[self.activeindex]) or np.any(qa > self.qmax[self.activeindex]):
            return False

        _, _, _, _, _, grip_error, Rdesired, RL = self.grip_task(qa)
        cosine = (np.trace(Rdesired.T @ RL) - 1.0) / 2.0
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        return np.linalg.norm(grip_error) <= self.grip_position_tolerance and angle <= self.grip_orientation_tolerance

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

    # Update - send a new joint command every time step
    def update(self):
        if not self.started:
            if not self.count_subscribers('/joint_states'):
                return
            if not self.planned:
                try:
                    self.plan_swing()
                except (ValueError, np.linalg.LinAlgError) as error:
                    self.stop('Joint trajectory planning failed: ' + str(error))
                    return
            self.started = True
            self.get_logger().info('Starting trajectory')

        self.t = self.t + self.dt
        self.now = self.get_clock().now()
        self.publish_contact_target()

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE

        t1 = self.Tready
        t2 = t1 + self.Tcontact
        t3 = t2 + self.Tstop
        t4 = t3 + self.Thold
        if self.t > t4 + 1e-9:
            if not self.future.done():
                self.future.set_result('Trajectory has ended')
            return

        if self.t < t1 - 1e-9:
            # JOINT MOTION from the initial configuration to the loaded ready pose
            qc, qcdot = goto5(self.t, self.Tready, self.q0, self.qready)
        else:
            qa = self.qc[self.activeindex].copy()
            if self.t <= t2 + 1e-9:
                # JOINT SPLINE tracked beneath the primary grip task
                t = float(np.clip(self.t - t1, 0.0, self.Tcontact))
                previous = max(0.0, t - self.dt)
                qref, _ = self.contact_reference(previous)
                qnext, _ = self.contact_reference(t)
            else:
                # STOP AND HOLD with the same grip-first controller
                if not self.stop_initialized:
                    self.stop('Stopping motion requires a captured contact state')
                    return
                t = self.t - t2
                qref, _ = self.stopping_reference(max(0.0, t - self.dt))
                qnext, _ = self.stopping_reference(t)

            # Match the reference displacement over this integration interval
            reference_velocity = (qnext - qref) / self.dt
            try:
                qadot, limited = self.track_joint_reference(qa, qref, reference_velocity)
            except (ValueError, np.linalg.LinAlgError) as error:
                self.stop('Joint tracking failed: ' + str(error))
                return
            qc = self.qc.copy()
            qc[self.activeindex] = qa + self.dt * qadot
            qcdot = np.zeros(self.N)
            qcdot[self.activeindex] = qadot

            if limited and self.t - self.last_limit_warning >= 1.0:
                self.get_logger().warn('Joint limits restrict the secondary joint motion; grip remains the primary task')
                self.last_limit_warning = self.t

        # Keep the bat contact frame fixed along the shaft
        qc[self.sliderindex] = self.contact_distance
        qcdot[self.sliderindex] = 0.0
        invalid = (~np.isfinite(qc) | ~np.isfinite(qcdot) | (qc < self.qmin - 1e-9) | (qc > self.qmax + 1e-9) | (np.abs(qcdot) > self.qspeed + 1e-8))
        if np.any(invalid):
            for i in np.flatnonzero(invalid):
                scale = 1.0 if i == self.sliderindex else 180.0 / np.pi
                unit = 'm' if i == self.sliderindex else 'deg'
                self.get_logger().error(f'{self.jointnames[i]}: command={scale*qc[i]:.3f} {unit}, limits=[{scale*self.qmin[i]:.3f}, {scale*self.qmax[i]:.3f}], velocity={scale*qcdot[i]:.3f} {unit}/s')
            self.stop('Trajectory exceeded a joint limit or produced a nonfinite command')
            return

        qc = np.clip(qc, self.qmin, self.qmax)
        self.qc = qc.copy()

        # Check contact using the configuration reached at this sample
        if not self.contact_checked and self.t >= t2 - 1e-9:
            qa = qc[self.activeindex].copy()
            _, _, pR, RR, JR, grip_error, Rdesired, RL = self.grip_task(qa)
            cosine = (np.trace(Rdesired.T @ RL) - 1.0) / 2.0
            angle_error = np.arccos(np.clip(cosine, -1.0, 1.0))
            self.check_contact(pR, RR, JR, qcdot[self.activeindex], grip_error, angle_error, self.t - t1)
            self.initialize_stop(qa, qcdot[self.activeindex])

        ##############################################################
        # FINISH BY PUBLISHING THE DATA

        header = Header(stamp=self.now.to_msg())
        self.pubjoint.publish(JointState(header=header, name=self.jointnames, position=qc.tolist(), velocity=qcdot.tolist()))


#
# Main Code
#
def main(args=None):
    # Initialize ROS
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends
    future = Future()

    trajectory = None

    try:
        # Initialize the trajectory generator node
        trajectory = TrajectoryNode('trajectory', future)

        # Keep running until interrupted or the trajectory completes
        rclpy.spin_until_future_complete(trajectory, future)

        # Report the reason for shutting down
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
        # Shutdown the node and ROS
        if trajectory is not None:
            trajectory.shutdown()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()


# '''
# twohand_trajectory.py

# Two-handed swing

# Node:    /trajectory
# Publish: /joint_states    sensor_msgs/JointState

# This publishes a kinematic animation for RVIZ.
# '''

# import rclpy
# import numpy as np

# from asyncio import Future
# from pathlib import Path
# import xml.etree.ElementTree as ET

# from rclpy.node import Node
# from sensor_msgs.msg import JointState
# from std_msgs.msg import Header
# from visualization_msgs.msg import Marker

# from ament_index_python.packages import get_package_share_directory
# from hw5code.KinematicChain import KinematicChain
# from utils.TransformHelpers import *
# from utils.TrajectoryUtils import *

# #
# # Trajectory Generator Node Class
# #
# # This inherits all the standard ROS node stuff, but adds an
# # update() method to be called regularly by an internal timer
# # and a shutdown() method to stop the timer.
# #
# # Arguments are the node name and a future object.
# #
# class TrajectoryNode(Node):

#     # Initialization.
#     def __init__(self, name, future):
#         # Initialize the node and store the future object.
#         super().__init__(name)
#         self.future = future

#         ##############################################################
#         # INITIALIZE YOUR TRAJECTORY DATA!

#         # Find the installed package and robot description.
#         packagepath = Path(get_package_share_directory('g1_baseball'))

#         self.declare_parameter('urdf_file', str(packagepath / 'urdf' / 'g1_baseball.urdf'))

#         urdf_file = self.get_parameter('urdf_file').value
#         robot = ET.parse(urdf_file).getroot()

#         # Define the list of movable joints from the URDF.
#         joints = [
#             joint for joint in robot.findall('joint')
#             if joint.get('type') in ('revolute', 'continuous', 'prismatic')
#         ]

#         self.jointnames = [joint.get('name') for joint in joints]
#         self.N = len(self.jointnames)

#         # Map a joint name to its index in the joint vector.
#         self.jointindex = {name: i for i, name in enumerate(self.jointnames)}

#         self.contact_distance = 0.50    # Location of ball contact on the bat
#         self.slidername = 'bat_tip_joint'
#         self.sliderindex = self.jointindex[self.slidername]

#         self.grip_spacing = 0.08 # distance from right hand to left hand on bat
#         self.left_offset = np.array([0.0, 0.0, -self.contact_distance - self.grip_spacing])

#         waistnames = [
#             'waist_yaw_joint',
#             'waist_roll_joint',
#             'waist_pitch_joint',
#         ]

#         suffixes = [
#             'shoulder_pitch_joint',
#             'shoulder_roll_joint',
#             'shoulder_yaw_joint',
#             'elbow_joint',
#             'wrist_roll_joint',
#             'wrist_pitch_joint',
#             'wrist_yaw_joint',
#         ]

#         rightnames = ['right_' + s for s in suffixes]
#         leftnames = ['left_' + s for s in suffixes]

#         # Active joints in the pelvis-to-bat kinematic chain.
#         self.activenames = waistnames + rightnames + leftnames

#         self.activeindex = np.array([self.jointindex[name] for name in self.activenames])

#         self.rightcolumns = np.arange(10)
#         self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])
        
#         self.elbowcolumns = np.array([self.activenames.index('right_elbow_joint'), self.activenames.index('left_elbow_joint')])

#         self.rightchain = KinematicChain(self, 'pelvis', 'bat_tip', waistnames + rightnames + [self.slidername])
#         self.leftchain = KinematicChain(self, 'pelvis', 'left_grip', waistnames + leftnames)
#         self.torsochain = KinematicChain(self, 'pelvis', 'torso_link', waistnames)

#         # Physical position and velocity limits from the URDF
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

#         # Define the initial joint configuration
#         self.q0 = np.zeros(self.N)
#         self.q0[self.sliderindex] = self.contact_distance
#         self.qc = self.q0.copy()


#         # Ready configuration.
#         self.qready = self.q0.copy()

#         # Initial position before swing
#         self.qready[self.activeindex] = np.radians(np.array([
#             # Waist
#             -30.000000,
#             0.000000,
#             0.000000,

#             # Right arm
#             -5.671858,    
#             -8.240805,   
#             17.358026,  
#             -29.334768,    
#             11.225728,
#             31.608298, 
#             -24.248279,  

#             # Left arm
#             -18.361127,    
#             -21.015172,   
#             -34.339709,  
#             36.959159,
#             5.902497,
#             -10.934463, 
#             45.202838,    
#         ]))

#         # Ensure all joints are within limits
#         for q in (self.q0, self.qready):
#             if np.any(q < self.qmin) or np.any(q > self.qmax):
#                 raise ValueError("Initial or ready pose exceeds joint limits")

#         # Compute the matched starting pose for the Cartesian swing.
#         self.qa_ready = self.qready[self.activeindex].copy()
#         pR, RR, _, _, RL, _ = self.both_fkin(self.qa_ready)

#         self.pstart = pR.copy()
#         self.Rgrip = RR.T @ RL

#         # Changeable parameters (will be replaced with baseball)
#         self.pcontact = np.array([0.692, 0.4, 0.104])
#         self.vcontact = np.array([-0.01703, 0.13487, 0.06339])
        
#         # Phase durations
#         self.Tready = 4.0
#         self.Tcontact = 3.3
#         self.Tstop = 1.0
#         self.Thold = 2.0

#         # Added for follow through
#         self.Textend = 1.2
#         self.Troll = 0.8
#         self.Twaist = self.Textend + self.Troll
#         self.Twrap = 1.8
#         self.Tfollow = self.Textend + self.Troll + self.Twrap
#         self.Tentry = 0.25
#         self.follow_initialized = False
#         self.waist_finish = np.radians(np.array([72.595, 29.7938, 26.933]))  
#         self.follow_waist_command = None   

#         # Arm wrapping during follow-through
#         self.Twrist_roll = self.Troll
#         self.Troll_wrap_overlap = 0.5
#         self.joint_wrap_changes = [
#             {
#                 'right_wrist_roll_joint': 15.0,
#                 'left_wrist_roll_joint': -15.0,
#             }
#         ]

#         # Task-space wrap after the first wrist roll
#         self.task_wrap_initialized = False
#         self.Tacross = 0.5 * self.Twrap

#         # Right-grip waypoint in torso coordinates
#         self.h_wrap_mid = np.array([0.30, 0.12, 0.24])

#         # Finish with the shaft pointing upward and backward
#         self.shaft_wrap_finish = np.array([-0.4, 0.0, 1.0])
#         self.shaft_wrap_finish /= np.linalg.norm(self.shaft_wrap_finish)
#         self.last_task_wrap_log = -np.inf


#         self.h_extend = np.array([0.48, -0.02, 0.18])
#         self.h_roll = np.array([0.46, 0.06, 0.22])
#         self.h_finish = np.array([0.14, 0.18, 0.32])
#         self.roll_angle = np.radians(45.0)
#         self.lam_follow = 3.0
#         self.elbow_follow_weight = 1.0

#         # Encode the bat shaft sweep during swing
#         self.sweep_direction = 1.0
#         self.radius_start = np.linalg.norm(self.pstart[:2])

#         self.radius_contact = np.linalg.norm(self.pcontact[:2])

#         if min(self.radius_start, self.radius_contact) < 1e-6:
#             raise ValueError('Sweep endpoints must be away from the pelvis axis')

#         self.angle_start = np.arctan2(self.pstart[1], self.pstart[0])
#         contact_angle = np.arctan2(self.pcontact[1], self.pcontact[0])

#         # Unwrap the contact angle in the selected travel direction
#         travel = (self.sweep_direction * (contact_angle - self.angle_start)) % (2.0 * np.pi)
#         self.angle_contact = self.angle_start + self.sweep_direction * travel

#         # Convert the desired contact velocity into polar components
#         radial = self.pcontact[:2] / self.radius_contact
#         tangent = np.array([-radial[1], radial[0]])

#         self.radius_velocity_contact = radial @ self.vcontact[:2]
#         self.angle_velocity_contact = (tangent @ self.vcontact[:2]) / self.radius_contact

#         if self.sweep_direction * self.angle_velocity_contact < -1e-8:
#             raise ValueError('Contact velocity opposes the selected sweep direction')

#         # prevents reversal in the angular quintic spline
#         if abs(self.angle_velocity_contact) * self.Tcontact > 2.5 * travel + 1e-8:
#             raise ValueError('Shorten Tcontact or reduce tangential contact speed to avoid angular reversal')

#         # Initially travel around the body before extending outward
#         self.Tradius = 0.35 * self.Tcontact

#         self.pstop = self.pcontact + 0.5 * self.Tstop * self.vcontact

#         # IK parameters.
#         self.lam = 20.0
#         self.gamma = 0.01

#         # Joint-driven motion after the existing extension phase
#         self.joint_wrap_initialized = False
#         self.lam_joint_wrap = 2.0

#         # Low priority orientation task
#         self.use_posture = True
#         self.lam_orientation = 2.0
#         self.orientation_tolerance = np.radians(5.0)

#         speed = np.linalg.norm(self.vcontact)
#         self.hit_direction = self.vcontact / speed
        
#         p_ready, R_ready, _, _, _, _ = self.both_fkin(self.qready[self.activeindex])
#         up = np.array([0.0, 0.0, 1.0])
#         self.shaft_contact = np.cross(self.hit_direction, up)

#         if np.linalg.norm(self.shaft_contact) < 1e-8:
#             # A vertical hit direction permits any horizontal shaft direction
#             self.shaft_contact = np.array([1.0, 0.0, 0.0])

#         self.shaft_contact /= np.linalg.norm(self.shaft_contact)

#         # Select the sign that points outward toward the contact region.
#         h_ready = p_ready - R_ready @ np.array([0.0, 0.0, self.contact_distance])

#         if self.shaft_contact @ (self.pcontact - h_ready) < 0.0:
#             self.shaft_contact *= -1.0

#         # Ready grip position expressed relative to the torso.
#         pbody, Rbody, _, _ = self.torsochain.fkin(self.qready[self.activeindex[:3]])

#         self.hready_body = Rbody.T @ (h_ready - pbody)

#         # Preferred grip position in front of the chest
#         self.hchest_body = self.hready_body.copy()
#         self.hchest_body[0] = max(self.hchest_body[0], 0.32)
#         self.hchest_body[2] = max(self.hchest_body[2], 0.20)

#         self.lam_hand = 3.0
#         self.Tchest = 0.25 * self.Tcontact

#         # Prefer the chest position early, then prioritize contact orientation.
#         self.Thandoff_start = 0.35 * self.Tcontact
#         self.Thandoff_end = 0.70 * self.Tcontact
    
#         # Debugger for checking if desired contact point + velo hit (delete afterwards)
#         self.contact_checked = False
#         self.contact_position_tolerance = 0.01    # 1 cm
#         self.contact_velocity_tolerance = 0.02    # 0.02 m/s
#         self.grip_position_tolerance = 0.01
#         self.grip_orientation_tolerance = np.radians(5.0)
#         self.last_limit_warning = -np.inf
        

#         # log info about chosen contact point and velo
#         self.get_logger().info(
#             "Contact point [pelvis, m]: "
#             + np.array2string(self.pcontact, precision=3)
#         )
        
#         self.get_logger().info(
#             "Contact velocity [pelvis, m/s]: "
#             + np.array2string(self.vcontact, precision=3)
#         )

#         ##############################################################
#         # SETUP THE LOGISTICS OF THE NODE.

#         # Add the publisher to send joint commands.
#         self.pubjoint = self.create_publisher(
#             JointState, '/joint_states', 10
#         )

#         # Desired contact location, displayed in RViz.
#         self.pubcontact = self.create_publisher(
#             Marker, '/contact_target', 10
#         )

#         # Wait for a subscriber inside update(), so initialization
#         # does not block ROS callbacks.
#         self.started = False

#         self.get_logger().info(
#             "Waiting for a /joint_states subscriber..."
#         )

#         # Set up the timer to update at 100 Hz, with (t=0)) occuring in
#         # the first update cycle (dt) from now.
#         self.dt = 0.01                      # 100Hz
#         self.t = -self.dt                   # Seconds since start
#         self.now = self.get_clock().now()   # ROS time since 1970
#         self.timer = self.create_timer(self.dt, self.update)
#         self.get_logger().info(
#             "Running with dt of %f seconds (%fHz)"
#             % (self.dt, 1/self.dt)
#         )

#     # Shutdown.
#     def shutdown(self):
#         # Destroy the timer, then shut down the node.
#         self.timer.cancel()
#         self.destroy_timer(self.timer)
#         self.destroy_node()

#     def both_fkin(self, qa): 
#         '''
#         Helper function
#         The contact point on the bat is modeled as a prismatic joint, however we do not want 
#         that joint to be moved during inverse kinematics so it must be removed from Jacobian
#         '''
#         # Right arm chain
#         qr = np.concatenate((qa[self.rightcolumns], np.array([self.contact_distance])))
#         pR, RR, JvR, JwR = self.rightchain.fkin(qr)

#         # Left arm chain
#         ql = qa[self.leftcolumns]
#         pL, RL, JvL, JwL = self.leftchain.fkin(ql)

#         JR = np.zeros((6, 17))
#         JL = np.zeros((6, 17))

#         # Remove slider column from right chain
#         JR[:, self.rightcolumns] = np.vstack((JvR[:, :10], JwR[:, :10]))

#         JL[:, self.leftcolumns] = np.vstack((JvL, JwL))
        
#         return pR, RR, JR, pL, RL, JL 
       
#     def sweetspot_reference(self, t):
#         '''
#         Helper function to sweep the sweet spot around the pelvis and through contact
#         '''
#         t = np.clip(t, 0.0, self.Tcontact)

#         angle, angledot = spline5(t, self.Tcontact, self.angle_start, self.angle_contact, 0.0, self.angle_velocity_contact, 0.0, 0.0)

#         # Begin with an angular sweep, keeping the initial radius.
#         if t < self.Tradius:
#             radius = self.radius_start
#             radiusdot = 0.0
#         else:
#             radius, radiusdot = spline5(t - self.Tradius, self.Tcontact - self.Tradius, self.radius_start, self.radius_contact, 0.0, self.radius_velocity_contact, 0.0, 0.0)

#         height, heightdot = spline5(t, self.Tcontact, self.pstart[2], self.pcontact[2], 0.0, self.vcontact[2], 0.0, 0.0)

#         c = np.cos(float(angle))
#         s = np.sin(float(angle))

#         pd = np.array([radius * c, radius * s, height])

#         vd = np.array([
#             radiusdot * c - radius * s * angledot,
#             radiusdot * s + radius * c * angledot,
#             heightdot
#         ])

#         return pd, vd

#     def solve_ik(self, J, xr, qa, waist_velocity = None):
#         '''
#         Helper function to resolve damped IK when a bound is reached
#         '''
#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

#         qdot = np.zeros(len(qa))
#         free = np.ones(len(qa), dtype=bool)

#         if waist_velocity is not None:
#             qdot[:3] = waist_velocity
#             free[:3] = False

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

#         # Remove floating-point overshoot at a bound
#         return np.clip(qdot, lower, upper), limited

#     def add_posture(self, J, pR, JR, RR, qa, qdot, t):
#         '''
#         Prefer hands in front of the torso early, then contact orientation
#         Preserve the primary sweet-spot and two-hand grip task velocity
#         '''

#         # Smoothly move the preferred grip location toward the chest.
#         hbody, hbodydot = goto5(np.clip(t, 0.0, self.Tchest), self.Tchest, self.hready_body, self.hchest_body)

#         pbody, Rbody, Jvbody, Jwbody = self.torsochain.fkin(qa[:3])

#         target_offset = Rbody @ hbody
#         htarget = pbody + target_offset

#         # Actual right grip position and its Jacobian
#         bat_offset = RR @ np.array([0.0, 0.0, self.contact_distance])

#         hactual = pR - bat_offset
#         Jhand = JR[:3] + self.skew(bat_offset) @ JR[3:]

#         # Jacobian of the chest target as the torso moves
#         Jtarget = np.zeros((3, len(qa)))
#         Jtarget[:, :3] = Jvbody - self.skew(target_offset) @ Jwbody

#         Jhand_relative = Jhand - Jtarget

#         hand_rate = (
#             Rbody @ hbodydot
#             + self.lam_hand * (htarget - hactual)
#         )

#         # Contact shaft direction, leaving shaft roll free
#         bat_axis = RR[:, 2]
#         E = RR[:, :2]

#         Jorientation = E.T @ JR[3:]
#         orientation_rate = E.T @ (
#             self.lam_orientation * np.cross(bat_axis, self.shaft_contact)
#         )

#         # Blend from the hand preference into the contact orientation
#         blend, _ = goto5(np.clip(t - self.Thandoff_start, 0.0, self.Thandoff_end - self.Thandoff_start), self.Thandoff_end - self.Thandoff_start, 0.0, 1.0)

#         hand_weight = 1.0 - float(blend)
#         orientation_weight = float(blend)

#         # Divide the hand task by bat length to give comparable scaling.
#         Jsecondary = np.vstack((hand_weight * Jhand_relative / self.contact_distance, orientation_weight * Jorientation))

#         secondary_rate = np.concatenate((hand_weight * hand_rate / self.contact_distance, orientation_weight * orientation_rate))

#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

#         free = (qdot > lower + 1e-8) & (qdot < upper - 1e-8)

#         if not np.any(free):
#             return qdot

#         # Apply the preference within the primary task's null space
#         Jfree = J[:, free]
#         N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree

#         projected = Jsecondary[:, free] @ N
#         remaining_rate = secondary_rate - Jsecondary @ qdot

#         A = projected @ projected.T + self.gamma**2 * np.eye(len(secondary_rate))

#         correction = np.zeros(len(qa))
#         correction[free] = N @ projected.T @ np.linalg.solve(A, remaining_rate)

#         # Keep the added correction within the available joint bounds
#         fraction = 1.0

#         for i in range(len(qa)):
#             if correction[i] > 0.0:
#                 fraction = min(fraction, (upper[i] - qdot[i]) / correction[i])
#             elif correction[i] < 0.0:
#                 fraction = min(fraction, (lower[i] - qdot[i]) / correction[i])

#         fraction = np.clip(fraction, 0.0, 1.0)

#         if fraction < 1.0:
#             fraction *= 0.99

#         qdot = qdot + fraction * correction

#         return qdot

#     #### Helper functions for follow through ####
#     def xyz_angles(self, R):
#         '''
#         R = Rx(a) Ry(b) Rz(c)
#         '''
#         b = np.arcsin(np.clip(R[0, 2], -1.0, 1.0))
#         if abs(np.cos(b)) > 1e-8:
#             a = np.arctan2(-R[1, 2], R[2, 2])
#             c = np.arctan2(-R[0, 1], R[0, 0])
#         else:
#             a = 0.0
#             c = np.arctan2(R[1, 0], R[1, 1])
#         return np.array([a, b, c])

#     def initialize_follow(self, qa, qdot):
#         '''
#         Snapshot the actual contact state
#         '''
#         self.task_wrap_initialized = False
#         self.joint_wrap_initialized = False
#         self.last_follow_velocity = qdot.copy()

#         self.follow_waist_start = qa[:3].copy()
#         self.follow_waist_rate = qdot[:3].copy()

#         if self.waist_finish is None:
#             self.follow_waist_end = self.follow_waist_start.copy()
#         else:
#             self.follow_waist_end = np.asarray(self.waist_finish, dtype=float).copy()

#         degrees = np.degrees(self.follow_waist_start)

#         # DELETE AFTER USE
#         self.get_logger().info('Reference contact waist [yaw, roll, pitch, deg]: ' + np.array2string(degrees, precision=4))

#         pR, RR, JR, _, _, _ = self.both_fkin(qa)
#         pT, RT, JvT, JwT = self.torsochain.fkin(qa[:3])
#         offset = RR @ np.array([0.0, 0.0, self.contact_distance])
#         h = pR - offset
#         vh = (JR[:3] + self.skew(offset) @ JR[3:]) @ qdot
#         vT = JvT @ qdot[:3]
#         wT = JwT @ qdot[:3]
#         hB = RT.T @ (h - pT)
#         vhB = RT.T @ (vh - vT - np.cross(wT, h - pT))
#         self.Rfollow_start = RT.T @ RR
#         wB = RT.T @ (JR[3:] @ qdot - wT)

#         self.follow_h = np.array([hB, self.h_extend, self.h_roll, self.h_finish])
#         self.follow_hdot = np.zeros((4, 3))
#         self.follow_hdot[0] = vhB
#         self.follow_hdot[1] = (self.h_roll - hB) / (self.Textend + self.Troll)
#         self.follow_hdot[2] = (self.h_finish - self.h_extend) / (self.Troll + self.Twrap)
#         # Stay extended while rolling, then retract during the wrap
#         self.follow_hdot[1, 0] = 0.0
#         self.follow_hdot[2, 0] = 0.0

#         # barrel upward and behind the torso
#         z = np.array([-0.4, 0.0, 1.0])
#         z /= np.linalg.norm(z)
#         x = np.array([0.0, 1.0, 0.0])
#         y = np.cross(z, x)
#         Rfinish = np.column_stack((x, y, z)) @ Rotz(self.roll_angle)
#         finish_angles = self.xyz_angles(self.Rfollow_start.T @ Rfinish)
#         roll_angles = np.array([0.0, 0.0, self.roll_angle])
#         finish_angles = roll_angles + (finish_angles - roll_angles + np.pi) % (2.0*np.pi) - np.pi
#         self.follow_angles = np.array([np.zeros(3), np.zeros(3), roll_angles, finish_angles])
#         self.follow_rates = np.zeros((4, 3))
#         self.follow_rates[0] = self.Rfollow_start.T @ wB
#         self.follow_rates[2] = finish_angles / (self.Troll + self.Twrap)

#         # Encourage extension, then bend for the finish
#         lower = self.qmin[self.activeindex[self.elbowcolumns]]
#         upper = self.qmax[self.activeindex[self.elbowcolumns]]
#         extended = np.clip(np.radians([80.0, 80.0]), lower + np.radians(2.0), upper - np.radians(2.0))
#         bent = np.clip(np.radians([-25.0, -25.0]), lower + np.radians(2.0), upper - np.radians(2.0))
#         self.follow_elbows = np.array([qa[self.elbowcolumns], extended, extended, bent])
#         self.follow_elbow_rates = np.zeros((4, 2))
#         self.follow_elbow_rates[0] = qdot[self.elbowcolumns]
#         self.follow_entry_velocity = qdot.copy()
#         self.follow_initialized = True
#         self.get_logger().info('Starting independent follow-through')

#     def waist_reference(self, t):
#         '''
#         Joint spline from actual contact waist state to the common endpoint.
#         '''
#         if t >= self.Twaist:
#             return self.follow_waist_end.copy(), np.zeros(3)
#         zero = np.zeros(3)

#         return spline5(max(t, 0.0), self.Twaist, self.follow_waist_start, self.follow_waist_end, self.follow_waist_rate, zero, zero, zero)

#     def follow_spline(self, t, points, velocities):
#         '''
#         Connected quintics with shared velocities and zero acceleration
#         '''
#         times = np.array([0.0, self.Textend, self.Textend + self.Troll, self.Tfollow])
#         t = float(np.clip(t, 0.0, self.Tfollow))
#         if t < times[1]:
#             i = 0
#         elif t < times[2]:
#             i = 1
#         else:
#             i = 2
#         zero = np.zeros_like(points[0])
#         return spline5(t - times[i], times[i + 1] - times[i], points[i], points[i + 1], velocities[i], velocities[i + 1], zero, zero)

#     def follow_command(self, t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL):

#         # Position to publish at the end of this integration step
#         waist_command, _ = self.waist_reference(t + self.dt)
#         waist_velocity = (waist_command - qa[:3]) / self.dt

#         waist_indices = self.activeindex[:3]

#         invalid_waist = (
#             not np.all(np.isfinite(waist_command))
#             or np.any(waist_command < self.qmin[waist_indices])
#             or np.any(waist_command > self.qmax[waist_indices])
#             or np.any(np.abs(waist_velocity) > self.qspeed[waist_indices] + 1e-8)
#         )

#         if invalid_waist:
#             self.stop('Waist follow-through spline exceeds URDF limits; adjust its target or duration')
#             return np.zeros(len(qa)), True

#         self.follow_waist_command = waist_command.copy()

#         # keep the existing extension controller unchanged
#         if t > self.Textend + 1e-9:
#             return self.joint_wrap_command(t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL, waist_velocity)

#         hB, vhB = self.follow_spline(t, self.follow_h, self.follow_hdot)
#         angles, rates = self.follow_spline(t, self.follow_angles, self.follow_rates)
#         elbows, elbow_rates = self.follow_spline(t, self.follow_elbows, self.follow_elbow_rates)

#         pT, RT, JvT, JwT = self.torsochain.fkin(qa[:3])
#         target_offset = RT @ hB
#         offset = RR @ np.array([0.0, 0.0, self.contact_distance])
#         h = pR - offset
#         Jhand = JR[:3] + self.skew(offset) @ JR[3:]
#         Jtarget = np.zeros((3, len(qa)))
#         Jtarget[:, :3] = JvT - self.skew(target_offset) @ JwT

#         # Follow-through primary task: grip position relative to torso + two-hand closure
#         J = np.vstack((Jhand - Jtarget, Jgrip, Jrelative))
#         hand_rate = RT @ vhB + self.lam * (pT + target_offset - h)
#         xr = np.concatenate((hand_rate, self.lam * grip_error, self.lam * eR(Rgrip_desired, RL)))
#         qdot, limited = self.solve_ik(J, xr, qa, waist_velocity=waist_velocity)

#         # Full relative grip orientation: roll at extension, then wrap upward
#         a, b, c = angles
#         ad, bd, cd = rates
#         Ra = Rotx(float(a))
#         Rab = Ra @ Roty(float(b))
#         RB = self.Rfollow_start @ Rab @ Rotz(float(c))
#         wB = self.Rfollow_start @ (np.array([ad, 0.0, 0.0]) + Ra @ np.array([0.0, bd, 0.0]) + Rab @ np.array([0.0, 0.0, cd]))
#         Jbody = np.zeros((3, len(qa)))
#         Jbody[:, :3] = JwT
#         Jrotation = JR[3:] - Jbody
#         rotation_rate = RT @ wB + self.lam_follow * eR(RT @ RB, RR)

#         Jelbow = np.zeros((2, len(qa)))
#         Jelbow[np.arange(2), self.elbowcolumns] = 1.0
#         elbow_rate = elbow_rates + self.lam_follow * (elbows - qa[self.elbowcolumns])
#         weight = self.elbow_follow_weight
#         orientation_weight, _ = goto5(np.clip(t - self.Textend, 0.0, self.Troll), self.Troll, 0.0, 1.0)
#         Jsecondary = np.vstack((float(orientation_weight) * Jrotation, weight * Jelbow))
#         secondary_rate = np.concatenate((float(orientation_weight) * rotation_rate, weight * elbow_rate))

#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])
#         # Secondary tasks must preserve the specified waist motion.
#         lower[:3] = waist_velocity
#         upper[:3] = waist_velocity
#         free = (qdot > lower + 1e-8) & (qdot < upper - 1e-8)
#         if np.any(free):
#             Jfree = J[:, free]
#             N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree
#             projected = Jsecondary[:, free] @ N
#             A = projected @ projected.T + self.gamma**2 * np.eye(len(secondary_rate))
#             correction = np.zeros(len(qa))
#             correction[free] = N @ projected.T @ np.linalg.solve(A, secondary_rate - Jsecondary @ qdot)
#             fraction = 1.0
#             for i in range(len(qa)):
#                 if correction[i] > 0.0:
#                     fraction = min(fraction, (upper[i] - qdot[i]) / correction[i])
#                 elif correction[i] < 0.0:
#                     fraction = min(fraction, (lower[i] - qdot[i]) / correction[i])
#             fraction = np.clip(fraction, 0.0, 1.0)
#             if fraction < 1.0:
#                 fraction *= 0.99
#             qdot += fraction * correction

#         # Match the incoming joint velocity, then smoothly hand over control
#         blend, _ = goto5(np.clip(t, 0.0, self.Tentry), self.Tentry, 0.0, 1.0)
#         entry = np.clip(self.follow_entry_velocity, lower, upper)
#         qdot = (1.0 - float(blend)) * entry + float(blend) * qdot
#         qdot[:3] = waist_velocity

#         self.last_follow_velocity = qdot.copy()
#         return qdot, limited

#     def initialize_joint_wrap(self, t, qa):
#         '''
#         Start joint references from the actual extended configuration.
#         '''
#         self.joint_wrap_start = t
#         points = [qa[3:].copy()]

#         lower = self.qmin[self.activeindex[3:]] + np.radians(2.0)
#         upper = self.qmax[self.activeindex[3:]] - np.radians(2.0)

#         for changes in self.joint_wrap_changes:
#             target = points[-1].copy()

#             for name, degrees in changes.items():
#                 i = self.activenames.index(name) - 3
#                 target[i] += np.radians(degrees)

#             points.append(np.clip(target, lower, upper))

#         self.joint_wrap_points = np.array(points)
#         self.joint_wrap_rates = np.zeros_like(self.joint_wrap_points)
#         self.joint_wrap_rates[0] = self.last_follow_velocity[3:].copy()

#         self.joint_wrap_initialized = True
#         self.get_logger().info('Starting wrist-roll, wrist-yaw, elbow-bend sequence')

#     def joint_wrap_reference(self, t):
#         '''
#         Joint spline for wrist roll phase of follow through
#         '''
#         t = float(np.clip(t, 0.0, self.Twrist_roll))
#         zero = np.zeros_like(self.joint_wrap_points[0])

#         return spline5(t, self.Twrist_roll, self.joint_wrap_points[0], self.joint_wrap_points[1], self.joint_wrap_rates[0], self.joint_wrap_rates[1], zero, zero)

#     def joint_wrap_command(self, t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL, waist_velocity):
#         '''
#         Follow joint references while preserving the two-hand grip.
#         The existing waist spline supplies the waist velocity.
#         '''
#         if not self.joint_wrap_initialized:
#             self.initialize_joint_wrap(t, qa)

#         elapsed = t - self.joint_wrap_start
#         overlap_start = self.Twrist_roll - self.Troll_wrap_overlap

#         # After the overlap, use only the task-space controller
#         if elapsed >= self.Twrist_roll:
#             return self.task_wrap_command(t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL, waist_velocity)

#         qreference, qreference_dot = self.joint_wrap_reference(t - self.joint_wrap_start)

#         # Primary task: maintain the relative two-hand grip
#         J = np.vstack((Jgrip, Jrelative))

#         xr = np.concatenate((self.lam * grip_error, self.lam * eR(Rgrip_desired, RL)))

#         qdot, limited = self.solve_ik(J, xr, qa, waist_velocity=waist_velocity)

#         # Joint motion is the preference beneath the grip constraint
#         preferred = np.zeros(len(qa))
#         preferred[:3] = waist_velocity

#         preferred[3:] = qreference_dot + self.lam_joint_wrap * (qreference - qa[3:])

#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

#         lower[:3] = waist_velocity
#         upper[:3] = waist_velocity

#         free = (qdot > lower + 1e-8) & (qdot < upper - 1e-8)

#         if np.any(free):
#             Jfree = J[:, free]
#             N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree

#             correction = np.zeros(len(qa))
#             correction[free] = N @ (preferred[free] - qdot[free])

#             fraction = 1.0

#             for i in range(len(qa)):
#                 if correction[i] > 0.0:
#                     fraction = min(fraction, (upper[i] - qdot[i]) / correction[i])
#                 elif correction[i] < 0.0:
#                     fraction = min(fraction, (lower[i] - qdot[i]) / correction[i])

#             fraction = np.clip(fraction, 0.0, 1.0)

#             if fraction < 1.0:
#                 fraction *= 0.99

#             qdot += fraction * correction

#         # Begin the task-space wrap before the wrist roll finishes
#         if elapsed >= overlap_start - 1e-9:
#             task_qdot, task_limited = self.task_wrap_command(t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL, waist_velocity)
#             blend, _ = goto5(np.clip(elapsed - overlap_start, 0.0, self.Troll_wrap_overlap), self.Troll_wrap_overlap, 0.0, 1.0)
#             blend = float(np.clip(blend, 0.0, 1.0))

#             qdot = (1.0 - blend) * qdot + blend * task_qdot
#             limited = limited or task_limited

#         qdot[:3] = waist_velocity
#         self.last_follow_velocity = qdot.copy()
#         return qdot, limited

#     def initialize_task_wrap(self, t, qa, pR, RR, JR):
#         '''
#         Start task wrapping from the actual post-roll state.
#         '''
#         self.task_wrap_start = t

#         pT, RT, JvT, JwT = self.torsochain.fkin(qa[:3])
#         qdot = self.last_follow_velocity

#         offset = RR @ np.array([0.0, 0.0, self.contact_distance])
#         h = pR - offset

#         Jhand = JR[:3] + self.skew(offset) @ JR[3:]
#         vh = Jhand @ qdot

#         vT = JvT @ qdot[:3]
#         wT = JwT @ qdot[:3]

#         self.task_h_start = RT.T @ (h - pT)
#         self.task_h_velocity = RT.T @ (
#             vh - vT - np.cross(wT, h - pT)
#         )

#         # Shared velocity through the intermediate hand waypoint
#         self.task_h_mid_velocity = (self.h_finish - self.task_h_start) / self.Twrap

#         self.task_R_start = RT.T @ RR
#         wB = RT.T @ (JR[3:] @ qdot - wT)
#         self.task_angle_velocity = self.task_R_start.T @ wB

#         # Build an orientation reference that brings the shaft upward/backward
#         start_axis = self.task_R_start[:, 2]
#         finish_axis = self.shaft_wrap_finish

#         axis = np.cross(start_axis, finish_axis)
#         length = np.linalg.norm(axis)
#         cosine = np.clip(start_axis @ finish_axis, -1.0, 1.0)
#         angle = np.arctan2(length, cosine)

#         if length > 1e-8:
#             axis /= length
#         else:
#             axis = self.task_R_start[:, 0].copy()

#         Q = Rotn(axis, float(angle))
#         self.task_angle_finish = self.xyz_angles(
#             self.task_R_start.T @ Q @ self.task_R_start
#         )

#         # Soft elbow-bending preference, not a required joint trajectory
#         self.task_elbow_start = qa[self.elbowcolumns].copy()

#         lower = self.qmin[self.activeindex[self.elbowcolumns]] + np.radians(2.0)
#         upper = self.qmax[self.activeindex[self.elbowcolumns]] - np.radians(2.0)

#         self.task_elbow_finish = np.clip(
#             self.task_elbow_start - np.radians(25.0),
#             lower, upper
#         )

#         self.task_wrap_initialized = True
#         self.get_logger().info('Starting task-space arm wrap')

#     def task_wrap_command(self, t, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL, waist_velocity):
#         '''
#         Move the hands toward the left shoulder while guiding the shaft
#         Preserve the existing prescribed waist motion
#         '''
#         if not self.task_wrap_initialized:
#             self.initialize_task_wrap(t, qa, pR, RR, JR)

#         tau = float(np.clip(t - self.task_wrap_start, 0.0, self.Twrap))
#         zero = np.zeros(3)

#         # Hand path: actual position --> across chest --> left shoulder
#         if tau < self.Tacross:
#             hB, vhB = spline5(tau, self.Tacross, self.task_h_start, self.h_wrap_mid, self.task_h_velocity, self.task_h_mid_velocity, zero, zero)
#         else:
#             hB, vhB = spline5(tau - self.Tacross, self.Twrap - self.Tacross, self.h_wrap_mid, self.h_finish, self.task_h_mid_velocity, zero, zero, zero)

#         angles, rates = spline5(tau, self.Twrap, zero, self.task_angle_finish, self.task_angle_velocity, zero, zero, zero)

#         a, b, c = angles
#         ad, bd, cd = rates

#         Ra = Rotx(float(a))
#         Rab = Ra @ Roty(float(b))
#         RB = self.task_R_start @ Rab @ Rotz(float(c))

#         wB = self.task_R_start @ (np.array([ad, 0.0, 0.0]) + Ra @ np.array([0.0, bd, 0.0]) + Rab @ np.array([0.0, 0.0, cd]))

#         pT, RT, JvT, JwT = self.torsochain.fkin(qa[:3])

#         # Hand-position task relative to the moving torso
#         offset = RR @ np.array([0.0, 0.0, self.contact_distance])
#         h = pR - offset
#         target_offset = RT @ hB
#         htarget = pT + target_offset

#         Jhand = JR[:3] + self.skew(offset) @ JR[3:]

#         Jtarget = np.zeros((3, len(qa)))
#         Jtarget[:, :3] = JvT - self.skew(target_offset) @ JwT

#         Jhand_relative = Jhand - Jtarget
#         hand_rate = RT @ vhB + self.lam * (htarget - h)

#         Jbody = np.zeros((3, len(qa)))
#         Jbody[:, :3] = JwT

#         E = RR[:, :2]
#         desired_axis = RT @ RB[:, 2]

#         Jshaft = E.T @ (JR[3:] - Jbody)
#         shaft_rate = E.T @ (RT @ wB + self.lam_orientation * np.cross(RR[:, 2], desired_axis))

#         # Give grip closure more weight in the combined bounded solve
#         J = np.vstack((5.0 * Jgrip, 2.0 * Jrelative, Jhand_relative, self.contact_distance * Jshaft))

#         xr = np.concatenate((5.0 * self.lam * grip_error, 2.0 * self.lam * eR(Rgrip_desired, RL), hand_rate, self.contact_distance * shaft_rate))

#         qdot, limited = self.solve_ik(J, xr, qa, waist_velocity=waist_velocity)

#         # Encourage elbow bending during the second half of the wrap
#         progress, _ = goto5(np.clip(tau - self.Tacross, 0.0, self.Twrap - self.Tacross), self.Twrap - self.Tacross, 0.0, 1.0)

#         elbow_target = self.task_elbow_start + float(progress) * (self.task_elbow_finish - self.task_elbow_start)

#         secondary = np.zeros(len(qa))
#         secondary[self.elbowcolumns] = self.lam_joint_wrap * (elbow_target - qa[self.elbowcolumns])

#         lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
#         upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])

#         lower[:3] = waist_velocity
#         upper[:3] = waist_velocity

#         free = (qdot > lower + 1e-8) & (qdot < upper - 1e-8)

#         if np.any(free):
#             Jfree = J[:, free]
#             N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree

#             correction = np.zeros(len(qa))
#             correction[free] = N @ secondary[free]

#             fraction = 1.0

#             for i in range(len(qa)):
#                 if correction[i] > 0.0:
#                     fraction = min(fraction, (upper[i] - qdot[i]) / correction[i])
#                 elif correction[i] < 0.0:
#                     fraction = min(fraction, (lower[i] - qdot[i]) / correction[i])

#             fraction = np.clip(fraction, 0.0, 1.0)

#             if fraction < 1.0:
#                 fraction *= 0.99

#             # Only the optional elbow preference is scaled here
#             qdot += fraction * correction

#         qdot[:3] = waist_velocity
#         self.last_follow_velocity = qdot.copy()

#         # Diagnose wrap progress and joints at position/velocity bounds.
#         if self.t - self.last_task_wrap_log >= 1.0:
#             binding = np.isclose(qdot, lower, atol=1e-6) | np.isclose(qdot, upper, atol=1e-6)
#             binding[:3] = False

#             if np.any(binding):
#                 names = [
#                     f'{self.activenames[i]} ({np.degrees(qa[i]):.1f} deg)'
#                     for i in np.flatnonzero(binding)
#                 ]
#                 self.get_logger().warn('Wrap joints at position/velocity bounds: ' + ', '.join(names))

#             self.last_task_wrap_log = self.t

#         return qdot, limited
#     ######

    
#     def publish_contact_target(self):
#         '''
#         Helper function to display the desired bat contact location
#         '''
#         marker = Marker()

#         marker.header.stamp = self.now.to_msg()
#         marker.header.frame_id = 'pelvis'

#         marker.ns = 'contact_target'
#         marker.id = 0
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD

#         marker.pose.position.x = float(self.pcontact[0])
#         marker.pose.position.y = float(self.pcontact[1])
#         marker.pose.position.z = float(self.pcontact[2])
#         marker.pose.orientation.w = 1.0

#         # Sphere diameter: 4 cm.
#         marker.scale.x = 0.04
#         marker.scale.y = 0.04
#         marker.scale.z = 0.04

#         marker.color.r = 1.0
#         marker.color.g = 0.0
#         marker.color.b = 0.0
#         marker.color.a = 1.0

#         self.pubcontact.publish(marker)
    
#     def check_contact(self, pR, RR, JR, qadot, grip_error, angle_error, t):
#         '''
#         Helper function to report contact using the current kinematics and commanded velocity
#         '''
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

#         # Zero deviation means the shaft is perpendicular to the hit direction
#         bat_axis = RR[:, 2]
#         cosine = np.clip(self.hit_direction @ bat_axis, -1.0, 1.0)
#         deviation = np.arcsin(abs(cosine))

#         orientation_success = deviation <= self.orientation_tolerance
#         orientation_result = 'SUCCESS' if orientation_success else 'FAILURE'
#         self.get_logger().info(
#             f'BAT ORIENTATION {orientation_result}: '
#             f'deviation from perpendicular={np.degrees(deviation):.2f} deg'
#         )

#         # Check the complete shaft direction, including its selected sign
#         cosine = np.clip(self.shaft_contact @ RR[:, 2], -1.0, 1.0)
#         shaft_error = np.arccos(cosine)

#         shaft_result = 'SUCCESS' if shaft_error <= self.orientation_tolerance else 'FAILURE'

#         self.get_logger().info(
#             f'SHAFT DIRECTION {shaft_result}: '
#             f'error={np.degrees(shaft_error):.2f} deg'
#         )

#     def skew(self, v):
#         x, y, z = v
#         return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    
#     def stop(self, reason):
#         '''
#         Finish without publishing an invalid command
#         '''
#         if not self.contact_checked:
#             self.get_logger().error('CONTACT FAILURE: trajectory stopped before contact.')
#             self.contact_checked = True
#         self.get_logger().error(reason)
#         if not self.future.done():
#             self.future.set_result(reason)

#     # Update - send a new joint command every time step.
#     def update(self):
#         # Do not advance the trajectory until the viewer is ready.
#         if not self.started:
#             if not self.count_subscribers('/joint_states'):
#                 return

#             self.started = True
#             self.get_logger().info("Starting trajectory")

#         # Increment trajectory time explicitly to avoid system jitter.
#         self.t = self.t + self.dt

#         # Use the current ROS time for the message timestamp.
#         self.now = self.get_clock().now()

#         self.publish_contact_target()

#         ##############################################################
#         # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.
        
#         # Define the phase boundaries.
#         t1 = self.Tready
#         t2 = t1 + self.Tcontact
#         t3 = t2 + self.Tfollow
#         t4 = t3 + self.Thold

#         if self.t > t4:
#             if not self.future.done():
#                 self.future.set_result("Trajectory has ended")
#             return

#         if self.t < t1:
#             # JOINT MOTION: Move from the initial configuration to the ready pose
#             qc, qcdot = goto5(self.t, self.Tready, self.q0, self.qready)

#         else:
#             # cartesian swing
#             t = self.t - t1
#             zero = np.zeros(3)

#             if self.t <= t2 + 1e-9: 
#                 # Phase 2 (ready --> contact)
#                 if self.t < t2:
#                     pd, vd = self.sweetspot_reference(t)
#                 else: 
#                     pd, vd = spline5(self.t - t2, self.Tstop, self.pcontact, self.pstop, self.vcontact, zero, zero, zero)
            
#             qa = self.qc[self.activeindex].copy()
#             pR, RR, JR, pL, RL, JL = self.both_fkin(qa)

#             # Left grip relative to right
#             offset = RR @ self.left_offset
#             grip_error = pR + offset - pL
#             Rgrip_desired = RR @ self.Rgrip

#             ##########################################################
#             # INVERSE KINEMATICS
            
#             # The grip target moves when the right arm moves
#             Jgrip = JL[:3] - JR[:3] + self.skew(offset) @ JR[3:]
#             Jrelative = JL[3:] - JR[3:]

#             if self.t <= t2 + 1e-9: 
#                 # contact controller
#                 J = np.vstack((JR[:3], Jgrip, Jrelative))
#                 xr = np.concatenate((vd + self.lam * ep(pd, pR), self.lam * grip_error, self.lam * eR(Rgrip_desired, RL)))
#                 qadot, limited = self.solve_ik(J, xr, qa)

#                 # Use remaining freedoms to make the shaft perpendicular to desired striking direction
#                 if self.use_posture: 
#                     qadot = self.add_posture(J, pR, JR, RR, qa, qadot, t)
#             else: 
#                 if not self.follow_initialized:
#                     self.stop('Follow-through requires a captured contact state')
#                     return
#                 qadot, limited = self.follow_command(self.t - t2, qa, pR, RR, JR, Jgrip, Jrelative, grip_error, Rgrip_desired, RL)
#                 if self.future.done(): 
#                     return

#             if limited and self.t - self.last_limit_warning >= 1.0:
#                 phase = 'Contact' if self.t <= t2 + 1e-9 else 'Follow-through'
#                 self.get_logger().warn(f'{phase}: physical joint limits are restricting IK.')
#                 self.last_limit_warning = self.t

#             if not self.contact_checked and t >= self.Tcontact - 1e-9:
#                 cosine = (np.trace(Rgrip_desired.T @ RL) - 1.0) / 2.0
#                 angle_error = np.arccos(np.clip(cosine, -1.0, 1.0))
#                 self.check_contact(pR, RR, JR, qadot, grip_error, angle_error, t)
#                 self.initialize_follow(qa, qadot)

#             qc = self.qc.copy()
#             qc[self.activeindex] = qa + self.dt * qadot

#             qc[self.activeindex] = np.clip(qc[self.activeindex], self.qmin[self.activeindex], self.qmax[self.activeindex])
#             # Only the post-contact controller supplies this waist command
#             if self.t > t2 + 1e-9:
#                 qc[self.activeindex[:3]] = self.follow_waist_command
#             qcdot = np.zeros(self.N)
#             qcdot[self.activeindex] = (qc[self.activeindex] - qa) / self.dt

#         # Keep the bat contact position fixed
#         qc[self.sliderindex] = self.contact_distance
#         qcdot[self.sliderindex] = 0.0

#         # Check positions, velocities, and physical joint limits.

#         ## DEBUGGER (delete afterwards) ####
#         invalid = (~np.isfinite(qc) | ~np.isfinite(qcdot) | (qc < self.qmin) | (qc > self.qmax))

#         if np.any(invalid):
#             if not self.contact_checked:
#                 self.contact_checked = True
#                 self.get_logger().error("CONTACT FAILURE: trajectory stopped before contact.")

#             self.get_logger().error(f"Invalid joint command at trajectory time {self.t:.3f} s")

#             for i in np.flatnonzero(invalid):
#                 name = self.jointnames[i]

#                 # The virtual slider uses meters; robot joints use radians.
#                 if i == self.sliderindex:
#                     previous = self.qc[i]
#                     command = qc[i]
#                     velocity = qcdot[i]
#                     lower = self.qmin[i]
#                     upper = self.qmax[i]

#                     unit = "m"
#                     velocity_unit = "m/s"

#                 else:
#                     previous = np.degrees(self.qc[i])
#                     command = np.degrees(qc[i])
#                     velocity = np.degrees(qcdot[i])
#                     lower = np.degrees(self.qmin[i])
#                     upper = np.degrees(self.qmax[i])

#                     unit = "deg"
#                     velocity_unit = "deg/s"

#                 self.get_logger().error(
#                     f"{name}: "
#                     f"previous={previous:.3f} {unit}, "
#                     f"command={command:.3f} {unit}, "
#                     f"limits=[{lower:.3f}, {upper:.3f}] {unit}, "
#                     f"velocity={velocity:.3f} {velocity_unit}"
#                 )

#             if not self.future.done():
#                 self.future.set_result("Trajectory exceeded a joint limit or produced a nonfinite command" )
            
#             return
#             #######

#         self.qc = qc.copy()

#         ##############################################################
#         # FINISH BY PUBLISHING THE DATA.

#         header = Header(stamp=self.now.to_msg())

#         self.pubjoint.publish(JointState(
#             header=header,
#             name=self.jointnames,
#             position=qc.tolist(),
#             velocity=qcdot.tolist()
#         ))


# #
# # Main Code
# #
# def main(args=None):
#     # Initialize ROS.
#     rclpy.init(args=args)

#     # Create a future object to signal when the trajectory ends.
#     future = Future()

#     trajectory = None

#     try:
#         # Initialize the trajectory generator node.
#         trajectory = TrajectoryNode('trajectory', future)

#         # Keep running until interrupted or the trajectory completes.
#         rclpy.spin_until_future_complete(trajectory, future)

#         # Report the reason for shutting down.
#         if future.done():
#             trajectory.get_logger().info(
#                 "Stopping: " + future.result()
#             )
#         else:
#             trajectory.get_logger().info(
#                 "Stopping: Interrupted"
#             )

#     except KeyboardInterrupt:
#         pass

#     finally:
#         # Shutdown the node and ROS.
#         if trajectory is not None:
#             trajectory.shutdown()

#         if rclpy.ok():
#             rclpy.shutdown()


# if __name__ == "__main__":
#     main()
