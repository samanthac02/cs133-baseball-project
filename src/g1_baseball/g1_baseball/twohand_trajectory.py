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

        self.activeindex = np.array([
            self.jointindex[name] for name in self.activenames
        ])

        self.rightcolumns = np.arange(10)
        self.leftcolumns = np.array([0, 1, 2, 10, 11, 12, 13, 14, 15, 16])
        
        self.elbowcolumns = np.array([self.activenames.index('right_elbow_joint'), self.activenames.index('left_elbow_joint')])

        self.rightchain = KinematicChain(self, 'pelvis', 'bat_tip', waistnames + rightnames + [self.slidername])
        self.leftchain = KinematicChain(self, 'pelvis', 'left_grip', waistnames + leftnames)
        self.torsochain = KinematicChain(self, 'pelvis', 'torso_link', waistnames) 

        # Define the initial joint configuration.
        # Initial configuration of the full robot.
        self.q0 = np.zeros(self.N)
        self.q0[self.sliderindex] = self.contact_distance
        self.qc = self.q0.copy()


        # Ready configuration.
        #
        #
        # Active joint order:
        # waist yaw/roll/pitch,
        # shoulder pitch/roll/yaw,
        # elbow,
        # wrist roll/pitch/yaw.
        self.qready = self.q0.copy()

        # Initial position before swing (CHANGE)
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

        # Compute the matched starting pose for the Cartesian swing.
        self.qa_ready = self.qready[self.activeindex].copy()

        pR, RR, _, pL, RL, _ = self.both_fkin(self.qa_ready)

        self.pstart = pR.copy()
        self.Rstart = RR.copy()

        self.plane_tilt = np.radians(10.0)
        self.swing_normal = self.Rstart @ Rotx(self.plane_tilt) @ np.array([0.0, 0.0, 1.0])
        self.swing_normal /= np.linalg.norm(self.swing_normal)

        self.beta_contact = pi/2 + self.plane_tilt
        self.betadot_contact = np.radians(5.0)

        # Phase durations.
        self.Tready = 4.0
        self.Tcontact = 3.0
        self.Textend = 1.2
        self.Troll = 1.0
        self.Twrap = 1.8
        self.Tfollow = self.Textend + self.Troll + self.Twrap
        self.Thold = 2.0

        self.follow_initialized = False

        # Swing should become flat 80% of the way to contact position
        self.flatten_angle = pi/2   

        # Sweep angles to choose initial endpoint pose
        self.theta_contact = np.radians(40.0)

        self.bat_offset = np.array([0.0, 0.0, self.contact_distance])

        Rflat = self.Rstart @ Rotx(self.flatten_angle)
        hstart = self.pstart - self.Rstart @ self.bat_offset
        hflat = hstart + np.array([0.0, 0.0, -0.07])
        pflat = hflat + Rflat @ self.bat_offset

        # Center of the horizontal swing arc
        center = np.array([0.0, 0.0, pflat[2]])
        radius = pflat - center

        # initial contact and finish positions
        self.pcontact = np.array([0.592, 0.1, 0.104]) # center + Rotz(self.theta_contact) @ radius       # CHANGEABLE PARAMETER

        # Center on the tilted rotation axis at the contact point's height along that axis
        center = self.swing_normal * np.dot(self.swing_normal, self.pcontact)
        radius_contact = self.pcontact - center
        radius_length = np.linalg.norm(radius_contact)

        if radius_length < 1e-6:
            raise ValueError("Contact point is too close to the swing axis")

        # Contact velocity tangent to the tilted reference arc.
        # direction = np.cross(self.swing_normal, radius_contact)
        # direction /= np.linalg.norm(direction)

        self.contact_speed = 0.15
        launch_angle = np.radians(25.0)
        self.vcontact = self.contact_speed * np.array([cos(launch_angle), 0.0, sin(launch_angle)]) # self.contact_speed * direction    # CHANGEABLE PARAMETER

        # ---- Divide ready --> contact into setup and sweep ---- 
        self.Tflatten = 1.2
        self.Tsweep = self.Tcontact - self.Tflatten

        self.sweep_radius = 0.30    # Shape of the sweet-spot path
        self.sweep_angle = np.radians(60.0)
        speed = np.linalg.norm(self.vcontact)
        tangent = self.vcontact / speed
        normal = np.array([0.0, 0.0, 1.0]) - np.dot(np.array([0.0, 0.0, 1.0]), tangent) * tangent # Sweep plane normal should be perpendicualr to contact velocity
        self.path_normal = - normal / np.linalg.norm(normal)
        radial = np.cross(tangent, self.path_normal)
        self.path_center = self.pcontact - self.sweep_radius * radial

        # work backwards around the arc to obtain sweep start
        self.path_rstart = Rotn(self.path_normal, -self.sweep_angle) @ (self.sweep_radius * radial)
        self.psweep_start = self.path_center + self.path_rstart
        self.phidot_contact = speed / self.sweep_radius
        self.beta_flat = self.beta_contact
        Rflat = self.Rstart @ Rotx(self.beta_flat)
        self.hsweep_start = self.psweep_start - Rflat @ self.bat_offset # Required grip position at beginning of sweep 

        # orientation sweep velocity at contact
        self.omega_contact = (self.theta_contact / self.sweep_angle) * self.phidot_contact
        self.betadot_contact = 0.0
        # -----------------------------------------------------------

        self.hstart = self.pstart - self.Rstart @ self.bat_offset
        Rturn_contact = Rotn(self.swing_normal, self.theta_contact)
        Rcontact = (Rturn_contact @ self.Rstart @ Rotx(self.beta_contact))
        wcontact = self.omega_contact * self.swing_normal

        contact_offset = Rcontact @ self.bat_offset
        self.hcontact = self.pcontact - contact_offset
        self.vhcontact = (self.vcontact - np.cross(wcontact, contact_offset))

        # IK parameters.
        self.lam = 20.0
        self.gamma = 0.02

        self.Wtask = np.diag( 
            [2.5, 2.5, 2.5, 1.0, 1.0, 1.0] + [7.5, 7.5, 7.5, 3.0, 3.0, 3.0]  # CHECK
            )

        # Joint velocity costs (follows same order as active joints): 
        # Want to discourage leaning and bending and prefer arm motion 
        self.joint_cost = np.array(
            [1.0, 100.0, 100.0] + [1.0] * 14
        )

        self.joint_cost[self.activenames.index('left_wrist_pitch_joint')] = 5.0 # discourage left wrist pitch

        
        self.mobility = np.diag (1.0 / self.joint_cost)

        # Joint limits for checking the commanded configuration.
        self.qmin = np.full(self.N, -np.inf)
        self.qmax = np.full(self.N,  np.inf)

        for joint in joints:
            if joint.get('type') == 'continuous':
                continue

            i = self.jointindex[joint.get('name')]
            limit = joint.find('limit')

            self.qmin[i] = float(limit.get('lower'))
            self.qmax[i] = float(limit.get('upper'))

        # ---- Secondary task - keeps all joint angles centered --------------
        qmin_active = self.qmin[self.activeindex]
        qmax_active = self.qmax[self.activeindex]

        # Ideal upper and lower bounds for joint angles
        preferred_lower = np.radians(-90.0)
        preferred_upper = np.radians(90.0)

        margin = np.radians(2.0)
        self.qpreferred_min = np.maximum(qmin_active + margin, preferred_lower)
        self.qpreferred_max = np.minimum(qmax_active - margin, preferred_upper)

        # Per-joint preferred ranges for secondary task 
        preferred_ranges = {
            'waist_roll_joint':           (-15.0, 15.0),
            'right_shoulder_pitch_joint': (-30.0, 30.0),
            'right_shoulder_roll_joint':  (-10.0, 10.0),
            'right_shoulder_yaw_joint':   (-30.0, 30.0),
        }

        for name, (lower, upper) in preferred_ranges.items():
            i = self.activenames.index(name)
            self.qpreferred_min[i] = max(self.qpreferred_min[i], np.radians(lower))
            self.qpreferred_max[i] = min(self.qpreferred_max[i], np.radians(upper))

        self.qcenter = 0.5 * (self.qpreferred_min + self.qpreferred_max)
        self.qhalfwidth = 0.5 * (self.qpreferred_max - self.qpreferred_min)
        self.lam_secondary = 0.3
        # --------------------------------------------------------------------

        # Ensure all joints are within limits
        for q in (self.q0, self.qready):
            if np.any(q < self.qmin) or np.any(q > self.qmax):
                raise ValueError("Initial or ready pose exceeds joint limits")


        self.qfinish = None

        # Debugger for checking if desired contact point + velo hit (delete afterwards)
        self.contact_checked = False
        self.contact_position_tolerance = 0.01    # 1 cm
        self.contact_velocity_tolerance = 0.02    # 0.02 m/s
        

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
        qr = np.concatenate((
            qa[self.rightcolumns],
            np.array([self.contact_distance])
        ))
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

        
    def initialize_follow(self):
        '''
        Helper function to initialize the follow-through at contact
        '''
        qa = self.qc[self.activeindex].copy()

        pbody, Rbody, _, _ = self.torsochain.fkin(qa[:3])

        # Hand positions:
        # contact --> extend --> roll over --> above left shoulder.
        hextend = self.hcontact + Rbody @ np.array([0.06, 0.02, 0.02])
        hroll = hextend + Rbody @ np.array([-0.02, 0.06, 0.04])
        hfinish = pbody + Rbody @ np.array([0.18, 0.16, 0.30])

        self.hfollow = np.array([self.hcontact, hextend, hroll, hfinish])

        # Continue the sweep without another large waist turn
        self.thetafollow = self.theta_contact + np.radians(np.array([0.0, 15.0, 25.0, 35.0]))

        # Finish with the bat pointing more upward.
        self.betafollow = np.array([self.beta_contact, self.beta_contact, self.beta_contact - np.radians(10.0), np.radians(35.0)])

        # Additional rotation about the bat's own shaft.
        self.rhofollow = np.radians(np.array([0.0, 0.0, 45.0, 60.0]))

        # Preferred elbow motion: extend within the joint limits, then bend for the finish.
        elbows = qa[self.elbowcolumns].copy()
        self.elbowfollow = np.array([elbows, np.radians([-45.0, -45.0]), np.radians([-45.0, -45.0]), np.radians([25.0, 35.0])])

        self.follow_initialized = True

    def follow_spline(self, t, points, vstart, vfirst = None):
        '''
        Helper function to create a spline for the follow through: three connected quintic splines
        '''
        durations = np.array([self.Textend, self.Troll, self.Twrap])

        times = np.concatenate(([0.0], np.cumsum(durations)))

        velocities = np.zeros_like(points, dtype=float)
        velocities[0] = vstart

        # Shared intermediate velocities prevent stopping at each point.=
        velocities[1] = ((points[2] - points[0]) / (times[2] - times[0]))
        velocities[2] = ((points[3] - points[1]) / (times[3] - times[1]))

        if vfirst is not None:
            velocities[1] = vfirst

        if t < times[1]:
            i = 0
        elif t < times[2]:
            i = 1
        else:
            i = 2

        localtime = np.clip(t - times[i], 0.0, durations[i])
        zero = np.zeros_like(points[0], dtype=float)

        return spline5(localtime, durations[i], points[i], points[i + 1], velocities[i], velocities[i + 1], zero, zero)

    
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
        t3 = t2 + self.Tfollow
        t4 = t3 + self.Thold

        if self.t > t4:
            if not self.future.done():
                self.future.set_result("Trajectory has ended")
            return

        if self.t < t1:
            # JOINT MOTION:
            # Move from the initial configuration to the ready pose.
            qc, qcdot = goto5(self.t, self.Tready, self.q0, self.qready)


        # In case we want a pause 
        # elif self.t < t2:
        #     # Hold the ready pose before swinging.
        #     qc = self.qready.copy()
        #     qcdot = np.zeros(self.N)

        elif self.t < t3:
            # Phase 2 and 3: cartesian swing
            t = self.t - t1

            if t < self.Tcontact: 
                # Phase 2 (ready --> contact)
                rho, rhodot = 0.0, 0.0

                if t < self.Tflatten: 
                    # Flatten bat and move to sweep start 
                    hd, hdot = goto5(t, self.Tflatten, self.hstart, self.hsweep_start)
                    beta, betadot = goto5(t, self.Tflatten, 0.0, self.beta_flat)

                    theta, thetadot = 0.0, 0.0

                else:
                    # Sweep through contact
                    tsweep = t - self.Tflatten
                    phi, phidot = spline5(tsweep, self.Tsweep, 0.0, self.sweep_angle, 0.0, self.phidot_contact, 0.0, 0.0)
                    phi, phidot = float(phi), float(phidot)

                    radius = Rotn(self.path_normal, phi) @ self.path_rstart

                    psweep = self.path_center + radius
                    vsweep = np.cross(phidot * self.path_normal, radius)
                    
                    # Rotate the bat as it progresses through the sweep.
                    theta = (self.theta_contact / self.sweep_angle) * phi

                    thetadot = (self.theta_contact / self.sweep_angle) * phidot

                    beta = self.beta_flat
                    betadot = 0.0

                    Rsweep = Rotn(self.swing_normal, theta) @ self.Rstart @ Rotx(beta)

                    wsweep = thetadot * self.swing_normal
                    offset = Rsweep @ self.bat_offset

                    # Convert the desired sweet-spot motion into grip motion.
                    hd = psweep - offset
                    hdot = vsweep - np.cross(wsweep, offset)

            else: 
                # Phase 3 (contact --> follow through)
                if not self.follow_initialized: 
                    self.initialize_follow()

                tfollow = t - self.Tcontact

                hd, hdot = self.follow_spline(tfollow, self.hfollow, self.vhcontact)
                theta, thetadot = self.follow_spline(tfollow, self.thetafollow, self.omega_contact)

                beta, betadot = self.follow_spline(tfollow, self.betafollow, self.betadot_contact)
                rho, rhodot = self.follow_spline(tfollow, self.rhofollow, 0.0, vfirst=0.0)
                elbow_d, elbow_dot = self.follow_spline(tfollow, self.elbowfollow, np.zeros(2))


            theta = float(theta)
            thetadot = float(thetadot)

            beta = float(beta)
            betadot = float(betadot)

            rho = float(rho)
            rhodot = float(rhodot)

            Rturn = Rotn(self.swing_normal, theta)
            Rtilt = Rturn @ self.Rstart @ Rotx(beta)
            Rd = Rtilt @ Rotz(rho)
            wd = thetadot * self.swing_normal + betadot * (Rturn @ self.Rstart @ np.array([1.0, 0.0, 0.0])) + rhodot * (Rtilt @ np.array([0.0, 0.0, 1.0]))
            
            barrel_offset = Rd @ self.bat_offset
            pd = hd + barrel_offset
            vd = hdot + np.cross(wd, barrel_offset)

            # Left grip relative to right
            offset = Rd @ self.left_offset
            pLd = pd + offset
            RLd = Rd
            vLd = vd + np.cross(wd, offset)
            wLd = wd

            ##########################################################
            # INVERSE KINEMATICS

            # Current active joint configuration.
            qa = self.qc[self.activeindex].copy()

            pR, RR, JR, pL, RL, JL = self.both_fkin(qa)  # Using defined helper function

            # Two pose errors
            e = np.concatenate((
                ep(pd, pR),
                eR(Rd, RR), 
                ep(pLd, pL),
                eR(RLd, RL)
            ))

            xr = np.concatenate((vd, wd, vLd, wLd)) + self.lam * e

            # Combined jacobian
            J = np.vstack((JR, JL))

            # Scaled damped inverse.
            Jbar = self.Wtask @ J
            xrbar = self.Wtask @ xr

            A = Jbar @ self.mobility @ Jbar.T + self.gamma**2 * np.eye(12)

            Jdamp = np.linalg.solve(A, Jbar @ self.mobility).T

            # Secondary joint preferences.
            qadot_primary = Jdamp @ xrbar
            reference_range = np.radians(90.0) 	# Narrower preferred ranges produce stronger centering
            qdot_secondary = self.lam_secondary * (reference_range / self.qhalfwidth)**2 * (self.qcenter - qa)

            # During follow-through, prefer extension followed by bending
            if t >= self.Tcontact:
                elbow_gain = 2.0
                qdot_secondary[self.elbowcolumns] = (elbow_dot + elbow_gain * (elbow_d - qa[self.elbowcolumns]))

            Jplus = np.linalg.pinv(Jbar)
            N = np.eye(len(self.activenames)) - Jplus @ Jbar

            qadot = qadot_primary + N @ qdot_secondary
            
            # ------ Debugger for checking if desired contact point + velo hit (delete afterwards) -----------
            if not self.contact_checked and t >= self.Tcontact:
                self.contact_checked = True

                # pR and JR were evaluated at the current configuration.
                pactual = pR
                vactual = JR[:3, :] @ qadot

                position_error = np.linalg.norm(pactual - self.pcontact)

                velocity_error = np.linalg.norm(vactual - self.vcontact)

                time_error = t - self.Tcontact

                success = (
                    np.isfinite(position_error)
                    and np.isfinite(velocity_error)
                    and abs(time_error) <= 1.5 * self.dt
                    and position_error <= self.contact_position_tolerance
                    and velocity_error <= self.contact_velocity_tolerance
                )

                result = "SUCCESS" if success else "FAILURE"

                self.get_logger().info(
                    f"CONTACT {result}: "
                    f"position error={1000*position_error:.2f} mm, "
                    f"velocity error={velocity_error:.4f} m/s, "
                    f"time offset={1000*time_error:.2f} ms"
                )

                self.get_logger().info(
                    "Actual contact velocity: "
                    + np.array2string(vactual, precision=4)
                    + " | Desired: "
                    + np.array2string(self.vcontact, precision=4)
                )

            # For only primary task
            # qadot = Jdamp @ xrbar

            # Integrate the active joints.
            qc = self.qc.copy()
            qc[self.activeindex] = qa + self.dt * qadot

            # All other joints remain stationary.
            qcdot = np.zeros(self.N)
            qcdot[self.activeindex] = qadot

        else:
            # Hold endpoint reached by inverse kinematics for now
            if self.qfinish is None: 
                self.qfinish = self.qc.copy()

            qc = self.qfinish.copy()
            qcdot = np.zeros(self.N)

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
