import math
import numpy as np
from rclpy.logging import LoggingSeverity
from .twohand_trajectory import TrajectoryNode
from utils.TrajectoryUtils import goto5


class SwingModel(TrajectoryNode):
    def __init__(self, contact_distance=0.50):
        super().__init__('swing_model', None, offline=True, contact_distance=contact_distance)
        self.get_logger().set_level(LoggingSeverity.ERROR)
        self.strike_velocity = self.vcontact.copy()
        right = sum(np.linalg.norm(s.Tshift[:3, 3]) for s in self.rightchain.chain) + self.contact_distance
        left = sum(np.linalg.norm(s.Tshift[:3, 3]) for s in self.leftchain.chain) + self.contact_distance + self.grip_spacing
        self.reach_radius = min(right, left) + self.contact_position_tolerance

        self.preparation_times = np.linspace(0., self.Tready, math.ceil(self.Tready / self.dt) + 1)[:-1]
        preparation = [goto5(t, self.Tready, self.q0, self.qready) for t in self.preparation_times]
        self.preparation_positions, self.preparation_velocities = map(np.array, zip(*preparation))
        self.preparation_valid = np.all(abs(self.preparation_velocities) <= self.qspeed + 1e-8)

    def estimate(self, target, incoming, duration):
        self.configure_contact(target, self.strike_velocity, duration, incoming)
        qa = self.qa_ready.copy()
        step = self.dt
        self.dt = .05
        try:
            for _ in range(80):
                qdot = self.planning_command(qa, target, np.zeros(3), duration)
                qa = np.clip(qa + self.dt * qdot, self.qmin[self.activeindex], self.qmax[self.activeindex])
            p, R, _, _, _, _ = self.both_fkin(qa)
            if (np.linalg.norm(p - target) > self.contact_position_tolerance
                    or not self.valid_grip_candidate(qa)
                    or np.any(abs(qa - self.qa_ready) > duration * self.qspeed[self.activeindex])):
                return None
            speed = np.linalg.norm(incoming)
            return float(1. - np.clip(abs(R[:, 2] @ incoming) / speed, 0., 1.)) if speed else 0.
        
        finally:
            self.dt = step

    def evaluate(self, target, incoming, duration, prepare, require_hit = True):
        self.configure_contact(target, self.strike_velocity, duration, incoming)
        self.plan_swing()
        planned_error = np.linalg.norm(self.both_fkin(self.qcontact)[0] - target)
        if require_hit and planned_error > self.contact_position_tolerance:
            return None
        step = self.dt
        times, positions, velocities = [], [], []
        preparation = self.Tready if prepare else 0.
        if prepare:
            if not self.preparation_valid:
                return None
            times.extend(self.preparation_times)
            positions.extend(self.preparation_positions)
            velocities.extend(self.preparation_velocities)
        qa = self.qa_ready.copy()
        times.append(preparation)
        positions.append(self.qready.copy())
        velocities.append(np.zeros(self.N))
        score = None
        contact = None
        try:
            for stopping, length in ((False, duration), (True, self.Tstop + self.Thold)):
                phase_times = np.linspace(0., length, math.ceil(length / step) + 1)
                reference = self.stopping_reference if stopping else self.contact_reference
                for previous, t in zip(phase_times[:-1], phase_times[1:]):
                    self.dt = t - previous
                    qref, _ = reference(previous)
                    qnext, _ = reference(t)
                    qdot, _ = self.track_joint_reference(qa, qref, (qnext - qref) / self.dt)
                    qa = qa + self.dt * qdot
                    if (not self.valid_grip_candidate(qa)
                            or not np.isfinite(qdot).all()
                            or np.any(abs(qdot) > self.qspeed[self.activeindex] + 1e-8)):
                        return None
                    q, v = self.q0.copy(), np.zeros(self.N)
                    q[self.activeindex], v[self.activeindex] = qa, qdot
                    times.append(preparation + (duration if stopping else 0.) + t)
                    positions.append(q)
                    velocities.append(v)
                if not stopping:
                    p, R, J, _, _, _ = self.both_fkin(qa)
                    miss_distance = float(np.linalg.norm(p - target))
                    velocity_error = float(np.linalg.norm(J[:3] @ qdot - self.strike_velocity))
                    verified_hit = (miss_distance <= self.contact_position_tolerance and velocity_error <= self.contact_velocity_tolerance)
                    if require_hit and not verified_hit:
                        return None
                    
                    speed = np.linalg.norm(incoming)
                    score = float(1. - np.clip(abs(R[:, 2] @ incoming) / speed, 0., 1.)) if speed else 0.
                    contact = p.copy()
                    self.initialize_stop(qa, qdot)
        finally:
            self.dt = step
        return {'times': np.array(times), 'positions': np.array(positions),
                'velocities': np.array(velocities), 'score': score,
                'contact_position': contact, 'contact_offset': preparation + duration, 
                'miss_distance': float(np.linalg.norm(contact - target)), 
                'velocity_error': velocity_error, 'verified_hit': verified_hit}
