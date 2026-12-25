"""Seeded online sampling and interaction measurements. No inputs to the planner."""
from collections import defaultdict
import hashlib
import math

import numpy as np

from envs.carla_gym.envs.bench2drive.catalog import scenario_family

DYNAMIC = {"flow", "oncoming", "cut_in", "crossing", "slow_lead"}


def scenario_order(tasks, indices, seed):
    """Cycle through families and types without replacing routes within an epoch."""
    rng = np.random.RandomState(seed % (2**32))
    buckets = defaultdict(lambda: defaultdict(list))
    for i in indices:
        name = tasks[i]["scenario_type"]
        buckets[scenario_family(name)][name].append(i)

    def interleave(groups):
        names = sorted(groups)
        rng.shuffle(names)
        return [groups[k][i] for i in range(max(map(len, groups.values()))) for k in names
                if i < len(groups[k])]

    families = {}
    for family, types in sorted(buckets.items()):
        families[family] = interleave({k: rng.permutation(v) for k, v in sorted(types.items())})
    return np.asarray(interleave(families), dtype=int)


def movers(dx, dy, dz, vx, vy, evx, evy, yaw):
    """Return (near, conflict) for a moving traffic participant in world coordinates."""
    d2 = dx*dx + dy*dy
    if (abs(dz) > 2.5 or d2 > 20.**2 or vx*vx + vy*vy < .5**2
            or dx * math.cos(yaw) + dy * math.sin(yaw) < -5.):
        return False, False
    rvx, rvy = vx - evx, vy - evy
    time = min(3., max(0., -(dx*rvx + dy*rvy) / max(rvx*rvx + rvy*rvy, 1e-6)))
    closest2 = (dx + time*rvx)**2 + (dy + time*rvy)**2
    return True, d2 <= 9.**2 or closest2 <= 6.**2


class Traffic:
    """Snapshot diagnostics. One reset creates all actors in HR, there is no respawn."""
    def __init__(self, world, ego):
        self.world, self.ego = world, ego.id
        self.ids = []
        starts = []
        for obj in world.get_actors():
            if obj.id == self.ego or not obj.type_id.startswith(("vehicle.", "walker.pedestrian.")):
                continue
            self.ids.append(obj.id)
            tf = obj.get_transform()
            starts.append((obj.type_id, round(tf.location.x, 1), round(tf.location.y, 1),
                           round(tf.location.z, 1), round(tf.rotation.yaw, 1)))
        self.initial = hashlib.sha256(repr(sorted(starts)).encode()).hexdigest()
        self.close, self.conflicts = set(), set()
        self.peers, self.hazards = {}, {}
        self.peak = self.both = self.conflict_ticks = self.simultaneous = 0

    def tick(self):
        snapshot = self.world.get_snapshot()
        ego = snapshot.find(self.ego)
        pose, velocity = ego.get_transform(), ego.get_velocity()
        origin, yaw = pose.location, math.radians(pose.rotation.yaw)
        near, risk = set(), set()
        for key in self.ids:
            other = snapshot.find(key)
            if other is None:
                continue
            pos, v = other.get_transform().location, other.get_velocity()
            close, threat = movers(pos.x - origin.x, pos.y - origin.y, pos.z - origin.z,
                                   v.x, v.y, velocity.x, velocity.y, yaw)
            if close:
                near.add(key)
            if threat:
                risk.add(key)
        self.observe(near, risk)

    def observe(self, near, risk):
        # Require three consecutive ticks per ID, so a one-tick pass does not qualify.
        self.peers = {k: self.peers.get(k, 0) + 1 for k in near}
        self.hazards = {k: self.hazards.get(k, 0) + 1 for k in risk}
        sustained = {k for k, v in self.peers.items() if v >= 3}
        threats = {k for k, v in self.hazards.items() if v >= 3}
        self.close.update(sustained)
        self.conflicts.update(threats)
        self.peak = max(self.peak, len(sustained))
        self.both = max(self.both, len(threats))
        self.conflict_ticks += int(bool(threats))
        self.simultaneous += int(len(sustained) >= 2 and bool(threats))

    def stats(self):
        return dict(moving_actors=len(self.close), conflict_actors=len(self.conflicts),
                    peak_moving=self.peak, peak_conflict=self.both, conflict_ticks=self.conflict_ticks,
                    multi_ticks=self.simultaneous, multi_interaction=self.simultaneous > 0)
