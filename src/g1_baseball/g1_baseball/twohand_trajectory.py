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
from g1_baseball.KinematicChain import KinematicChain, JointType, parse_HTML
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
    def __init__(self, name, future, offline=False, contact_distance=0.50):
        # Initialize the node and store the future object
        super().__init__(name)
        self.future = future
        self.offline = offline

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

        self.contact_distance = float(contact_distance)    # Location of ball contact (sweet spot) along the bat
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
        
        # Joint-motion penalties
        joint_weights = {
             'right_shoulder_pitch_joint': 1.0, 
             'right_shoulder_roll_joint': 1.0,
             'right_shoulder_yaw_joint': 1.0,
             'left_shoulder_pitch_joint': 1.0,
             'left_shoulder_roll_joint': 1.0,
             'left_shoulder_yaw_joint': 1.0,
             # 'left_wrist_roll_joint': 100.0,
             # 'left_wrist_pitch_joint': 100.0,
		}
        self.ik_weights = np.array([joint_weights.get(name, 1.0) for name in self.activenames])
		    

        self.activeindex = np.array([self.jointindex[name] for name in self.activenames])

        self.rightcolumns = np.arange(10)
        self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])

        self.rightchain = self.make_chain(urdf_file, 'bat_tip', waistnames + rightnames + [self.slidername])
        self.leftchain = self.make_chain(urdf_file, 'left_grip', waistnames + leftnames)
        self.torsochain = self.make_chain(urdf_file, 'torso_link', waistnames)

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
        self.Rgrip = RR.T @ RL      # ready-pose relationship

        # Changeable parameters (will be replaced with baseball)
        self.pcontact = np.array([0.792, 0.4, 0.104])
        self.vcontact = np.array([-0.01703, 0.13487, 0.06339])
        
        # Phase durations
        self.Tready = 4.0
        self.Tcontact = 3.3
        self.Tstop = 3.0
        self.Thold = 2.0

        # Grip correction and joint reference tracking
        self.lam = 20.0
        self.lam_joint = 5.0
        self.gamma = 0.01
        self.lam_hand = 3.0
        self.lam_orientation = 2.0

        # Use one mapped intermediate pose to retain the existing swing shape
        self.Twaypoint = 0.30 * self.Tcontact
        self.plan_iterations = 300
        self.plan_position_tolerance = 0.001
        self.plan_grip_tolerance = 0.0001
        self.planned = False
        self.stop_initialized = False

        self.configure_contact(self.pcontact, self.vcontact)

        # Contact diagnostics
        self.contact_checked = False
        self.contact_position_tolerance = 0.01
        self.contact_velocity_tolerance = 0.02
        self.grip_position_tolerance = 0.01
        self.grip_orientation_tolerance = np.radians(5.0)
        self.orientation_tolerance = np.radians(5.0)
        self.last_limit_warning = -np.inf
        if not offline:
            self.get_logger().info('Contact point [pelvis, m]: ' + np.array2string(self.pcontact, precision=3))
            self.get_logger().info('Contact velocity [pelvis, m/s]: ' + np.array2string(self.vcontact, precision=3))

        ##############################################################
        # SETUP THE LOGISTICS OF THE NODE

        if offline:
            self.dt = 0.01
            return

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

    def make_chain(self, urdf_file, tip, names):
        if not self.offline:
            return KinematicChain(self, 'pelvis', tip, names)
        chain = KinematicChain.__new__(KinematicChain)
        chain.node = self
        chain.chain = parse_HTML(self, Path(urdf_file).read_text(), 'pelvis', tip)
        active = [step for step in chain.chain if step.type != JointType.FIXED]
        for index, step in enumerate(active):
            step.dof = index
        chain.dofs = len(active)
        return chain

    def configure_contact(self, position, velocity, duration=None, incoming_velocity=None):
        self.pcontact = np.asarray(position, dtype=float).copy()
        self.vcontact = np.asarray(velocity, dtype=float).copy()
        if duration is not None:
            self.Tcontact = float(duration)
        self.Twaypoint = 0.30 * self.Tcontact
        self.planned = False
        self.stop_initialized = False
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

        speed = np.linalg.norm(self.vcontact)
        direction = self.vcontact if speed > 1e-8 else self.pcontact - self.pstart
        if incoming_velocity is not None and np.linalg.norm(incoming_velocity) > 1e-8:
            direction = np.asarray(incoming_velocity)
        if np.linalg.norm(direction) < 1e-8:
            direction = np.array([1.0, 0.0, 0.0])
        self.hit_direction = direction / np.linalg.norm(direction)
        self.shaft_contact = np.cross(self.hit_direction, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(self.shaft_contact) < 1e-8:
            self.shaft_contact = np.array([1.0, 0.0, 0.0])
        self.shaft_contact /= np.linalg.norm(self.shaft_contact)
        hready = self.pstart - self.both_fkin(self.qa_ready)[1] @ np.array([0.0, 0.0, self.contact_distance])
        if self.shaft_contact @ (self.pcontact - hready) < 0.0:
            self.shaft_contact *= -1.0

        pbody, Rbody, _, _ = self.torsochain.fkin(self.qa_ready[:3])
        self.hready_body = Rbody.T @ (hready - pbody)
        self.hchest_body = self.hready_body.copy()
        self.hchest_body[0] = max(self.hchest_body[0], 0.32)
        self.hchest_body[2] = max(self.hchest_body[2], 0.20)
        self.Tchest = 0.25 * self.Tcontact
        self.Thandoff_start = 0.35 * self.Tcontact
        self.Thandoff_end = 0.70 * self.Tcontact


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
        '''
        Ensure that both hands follow the bat
        This is the primary task 
        '''
        pR, RR, JR, pL, RL, JL = self.both_fkin(qa)
        offset = RR @ self.left_offset
        grip_error = pR + offset - pL
        Rdesired = RR @ self.Rgrip
        Jposition = JL[:3] - JR[:3] + self.skew(offset) @ JR[3:]    # the skew matrix represents cross products to account for sweet spot offset
        Jrotation = JL[3:] - JR[3:]
        J = np.vstack((Jposition, Jrotation))
        xr = self.lam * np.concatenate((grip_error, eR(Rdesired, RL)))
        return J, xr, pR, RR, JR, grip_error, Rdesired, RL

    def velocity_bounds(self, qa):
        '''
        Helper function to compute lower/upper bounds for active joints
        We use this to enforce joint limits
        '''
        lower = np.maximum((self.qmin[self.activeindex] - qa) / self.dt, -self.qspeed[self.activeindex])
        upper = np.minimum((self.qmax[self.activeindex] - qa) / self.dt, self.qspeed[self.activeindex])
        return lower, upper

    def solve_ik(self, J, xr, qa):
        '''
        Helper function to calculate inverse kinematics: solves the primary grip task and fix any joints that exceed a bound
        Uses a damped pseudoinverse
        After each damped solve, this function finds the worst violating joint, fixes it at its allowable bound, removes that joint
        from the free unknowns, and then resolves using the remaining joints
        '''
        lower, upper = self.velocity_bounds(qa)
        qdot = np.zeros(len(qa))
        free = np.ones(len(qa), dtype=bool)
        limited = False

        for _ in range(len(qa) + 1):
            if not np.any(free):
                break
            scale = 1.0 / np.sqrt(self.ik_weights[free])
            Jfree = J[:, free] * scale
            remaining = xr - J[:, ~free] @ qdot[~free]
            A = Jfree @ Jfree.T + self.gamma**2 * np.eye(len(xr))
            qdot[free] = scale * (Jfree.T @ np.linalg.solve(A, remaining))
            violation = np.maximum(lower - qdot, qdot - upper)
            violation[~free] = -np.inf
            i = int(np.argmax(violation))
            if violation[i] <= 1e-10:
                break
            qdot[i] = np.clip(qdot[i], lower[i], upper[i])
            free[i] = False
            limited = True

        return np.clip(qdot, lower, upper), limited     # returns the bounded qdot and whether the motion was limited or not

    def add_task(self, Jprimary, Jsecondary, desired, qa, qdot):
        '''
        Add a lower priority task without changing the achieved primary velocity using the remaining DoFs
        These make the secondary task
        '''
        lower, upper = self.velocity_bounds(qa)
        qdot = qdot.copy()
        free = np.ones(len(qa), dtype=bool)
        limited = False

        for _ in range(len(qa) + 1):
            if not np.any(free):
                break
            scale = 1.0 / np.sqrt(self.ik_weights[free])
            Jfree = Jprimary[:, free] * scale
            N = np.eye(np.count_nonzero(free)) - np.linalg.pinv(Jfree, rcond=1e-8) @ Jfree
            projected = (Jsecondary[:, free] * scale) @ N
            A = projected @ projected.T + self.gamma**2 * np.eye(len(desired))
            correction = np.zeros(len(qa))
            correction[free] = scale * (N @ projected.T @ np.linalg.solve(A, desired - Jsecondary @ qdot))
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

        return np.clip(qdot, lower, upper), limited     # returns in same format as solve_ik()

    def sweetspot_reference(self, t):
        '''
        Helper function for planning the motion of the sweet spot so it can performed as a joint spline
        '''
        t = float(np.clip(t, 0.0, self.Tcontact))
        if not self.polar_guide:
            zero = np.zeros(3)
            return spline5(t, self.Tcontact, self.pstart, self.pcontact, zero, self.vcontact, zero, zero)

        angle, angledot = spline5(t, self.Tcontact, self.angle_start, self.angle_contact, 0.0, self.angle_velocity_contact, 0.0, 0.0)

        # intially, radius is held constant, and then changes through a quintic
        if t < self.Tradius:
            radius, radiusdot = self.radius_start, 0.0
        else:
            radius, radiusdot = spline5(t - self.Tradius, self.Tcontact - self.Tradius, self.radius_start, self.radius_contact, 0.0, self.radius_velocity_contact, 0.0, 0.0)
        height, heightdot = spline5(t, self.Tcontact, self.pstart[2], self.pcontact[2], 0.0, self.vcontact[2], 0.0, 0.0)

        # Sweep of the bat during the swing is describe using radius around pelvis, angle, and height
        c, s = np.cos(float(angle)), np.sin(float(angle))
        pd = np.array([radius * c, radius * s, height])
        vd = np.array([radiusdot * c - radius * s * angledot, radiusdot * s + radius * c * angledot, heightdot])
        return pd, vd

    def planning_posture(self, Jprimary, qa, qdot, t, pR, RR, JR):
        '''
        Helper function to shape the mapped configuration while preserving grip and sweet spot velocity
        Blends between keeping a hand anchor in front of the torso and shaping the desired contact shaft direction
        '''
        hbody, hbodydot = goto5(np.clip(t, 0.0, self.Tchest), self.Tchest, self.hready_body, self.hchest_body)
        pbody, Rbody, Jvbody, Jwbody = self.torsochain.fkin(qa[:3])
        target_offset = Rbody @ hbody
        bat_offset = RR @ np.array([0.0, 0.0, self.contact_distance])
        h = pR - bat_offset     # inferred right-hand position
        Jhand = JR[:3] + self.skew(bat_offset) @ JR[3:]    # skew used because of the sweet spot offset that needs to be accounted for
        Jtarget = np.zeros((3, len(qa)))
        Jtarget[:, :3] = Jvbody - self.skew(target_offset) @ Jwbody
        hand_rate = Rbody @ hbodydot + self.lam_hand * (pbody + target_offset - h)
        E = RR[:, :2]
        # Control shaft tile while leaving the rotation around the shaft free
        Jshaft = E.T @ JR[3:]
        shaft_rate = E.T @ (self.lam_orientation * np.cross(RR[:, 2], self.shaft_contact))
        blend, _ = goto5(np.clip(t - self.Thandoff_start, 0.0, self.Thandoff_end - self.Thandoff_start), self.Thandoff_end - self.Thandoff_start, 0.0, 1.0)
        blend = float(blend)
        J = np.vstack(((1.0 - blend) * (Jhand - Jtarget) / self.contact_distance, blend * Jshaft))
        xr = np.concatenate(((1.0 - blend) * hand_rate / self.contact_distance, blend * shaft_rate))
        return self.add_task(Jprimary, J, xr, qa, qdot)[0]

    def planning_command(self, qa, pd, vd, t):
        '''
        Helper function for moving between the planning hierarchies as time progresses
        During the first interval: primary task remains but secondary goal to keep hands near loaded torso-relative location and no shaft tilt rate
        During second interval: Same primary task but secondary goal to follow the Cartesian sweet-spot guide and chest-hand and shaft-direction preferences
        '''
        Jg, grip_rate, pR, RR, JR, _, _, _ = self.grip_task(qa)
        qdot, _ = self.solve_ik(Jg, grip_rate, qa)

        if t <= self.Twaypoint:
            # Keep the hands near their loaded position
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

            # Prefer zero shaft tilt velocity during the loaded stage
            E = RR[:, :2]
            Jshaft = E.T @ JR[3:]
            Jprimary = np.vstack((Jg, Jhand_relative))
            # First stage
            return self.add_task(Jprimary, Jshaft, np.zeros(2), qa, qdot)[0]

        qdot, _ = self.add_task(Jg, JR[:3], vd + self.lam * (pd - pR), qa, qdot)
        # Second stage
        return self.planning_posture(np.vstack((Jg, JR[:3])), qa, qdot, t, pR, RR, JR)

    def plan_swing(self):
        '''
        Helper function that selects the best possible endpoint to hit the contact position at the desired velocity
        Map the existing sweep to a consistent sequence of joint configurations
        Priority list: 
        1. Sweet spot position errors
        2. Better shaft alignment
        '''
        self.get_logger().info('Planning grip-preserving contact joint spline')
        qa = self.qa_ready.copy()
        self.qwaypoint = qa.copy()
        self.qdotwaypoint = np.zeros(len(qa))
        last_valid = qa.copy()
        last_velocity = np.zeros(len(qa))
        candidates = [qa.copy()]
        count = int(np.ceil(self.Tcontact / self.dt))   # Simulates ~330 planning steps

        for k in range(count):
            t = k * self.dt
            step = min(self.dt, self.Tcontact - t)
            pd, vd = self.sweetspot_reference(t)
            qdot = self.planning_command(qa, pd, vd, t)
            qa = np.clip(qa + step * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])

            if self.valid_grip_candidate(qa):   # Checks if the grip remains intact as required
                candidates.append(qa.copy())
                last_valid, last_velocity = qa.copy(), qdot.copy()

            if t < self.Twaypoint <= t + step + 1e-9:
                # save the waypoint midway through the proposed motion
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

        # This is the case where the point is unreachable --> robot performs its closest swing
        if np.linalg.norm(pR - self.pcontact) > self.contact_position_tolerance:
            self.get_logger().warn('Target was not reached by the local planner; executing the best grip-preserving endpoint found')

        self.planned = True

    def contact_reference(self, t):
        '''
        Helper function to construct the joint splines
        '''
        t = float(np.clip(t, 0.0, self.Tcontact))
        zero = np.zeros(len(self.qa_ready))
        if t < self.Twaypoint:
            return spline5(t, self.Twaypoint, self.qa_ready, self.qwaypoint, zero, self.qdotwaypoint, zero, zero)
        return spline5(t - self.Twaypoint, self.Tcontact - self.Twaypoint, self.qwaypoint, self.qcontact, self.qdotwaypoint, self.qdotcontact, zero, zero)

    def initialize_stop(self, qa, qdot):
        '''
        Helper function to capture the computed joint state and actually reached joint velocity at contact
        Start the stop from the actual contact position and incoming velocity
        '''
        self.qstop_start = qa.copy()
        self.qstop_velocity = qdot.copy()
        self.stop_initialized = True
        endpoint = qa + 0.5 * self.Tstop * qdot
        if np.any(endpoint < self.qmin[self.activeindex]) or np.any(endpoint > self.qmax[self.activeindex]):
            self.get_logger().warn('Nominal stop extends beyond a joint limit; bounded grip-first tracking will restrict the motion')

    def stopping_reference(self, t):
        '''
        Integrate the contact joint velocity with a smooth decrease to zero 
        This makes the follow through of the swing smooth - continues the incoming direction while reducing its speed
        '''
        u = float(np.clip(t / self.Tstop, 0.0, 1.0))
        qref = self.qstop_start + self.Tstop * self.qstop_velocity * (u - u**3 + 0.5 * u**4)
        qrefdot = self.qstop_velocity * (1.0 - 3.0 * u**2 + 2.0 * u**3)
        return qref, qrefdot

    def track_joint_reference(self, qa, qref, reference_velocity):
        '''
        Primary task keeps the hands attached and secondary task follows the joints
        '''
        Jg, grip_rate, _, _, _, _, _, _ = self.grip_task(qa)
        # Solve the primary task
        qdot, limited = self.solve_ik(Jg, grip_rate, qa)
        preferred = reference_velocity + self.lam_joint * (qref - qa)

        # Solve the secondary task
        qdot, secondary_limited = self.add_task(Jg, np.eye(len(qa)), preferred, qa, qdot)
        return qdot, limited or secondary_limited   # note whether one of the tasks was limited by joint angles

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
        '''
        Helper function to ensure that the grip remains valid
        '''
        if not np.all(np.isfinite(qa)):
            return False
        if np.any(qa < self.qmin[self.activeindex]) or np.any(qa > self.qmax[self.activeindex]):
            return False

        _, _, _, _, _, grip_error, Rdesired, RL = self.grip_task(qa)
        cosine = (np.trace(Rdesired.T @ RL) - 1.0) / 2.0
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        return np.linalg.norm(grip_error) <= self.grip_position_tolerance and angle <= self.grip_orientation_tolerance

    def skew(self, v):
        '''
        Helper function to a turn a 3D vector into a matrix that performs a cross product
        Used to help account for how rotating the bat or torso moves a point located away from its frame origin
        '''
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

            # integrate the active joint velocities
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
