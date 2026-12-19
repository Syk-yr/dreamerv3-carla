"""World-space obstacle boxes shared by the HR birdview and reward for one tick."""
from collections import defaultdict

import carla


# A worker owns one synchronous world. A map reload changes its episode id.
_world_id = None
_cells = {}
_hidden = set()


def _level(world):
    global _world_id, _cells
    if world.id != _world_id:
        cells = defaultdict(list)
        labels = carla.CityObjectLabel
        for label in (labels.Car, labels.Bus, labels.Truck, labels.TrafficSigns,
                      labels.Poles, labels.GuardRail, labels.Fences):
            for obj in world.get_environment_objects(label):
                box = obj.bounding_box
                e, p = box.extent, box.location
                # A single large curved mesh's enclosing box can cover the road.
                if 0 < min(e.x, e.y) and max(e.x, e.y) <= 12 and e.z > .1:
                    cells[int(p.x // 32), int(p.y // 32)].append((obj.id, box))
        _world_id, _cells = world.id, cells
        _hidden.clear()
    return _cells


def set_parked_visible(world, ids, visible):
    """Keep the cached map consistent when ParkingExit reserves occupied slots."""
    if ids:
        _level(world)
        world.enable_environment_objects(ids, visible)
        if visible:
            _hidden.difference_update(ids)
        else:
            _hidden.update(ids)


def reserve_parking(world, slots):
    """Free only the baked Town15 cars covering a requested parking slot."""
    ids = {obj.id for obj in world.get_environment_objects(carla.CityObjectLabel.Any)
           if obj.name.startswith('BP_ParkCars') and any(
               obj.transform.location.distance(slot.location) < 5.25 and
               abs((obj.transform.location - slot.location).dot_2d(slot.get_right_vector())) < 2.2
               for slot in slots)}
    set_parked_visible(world, ids, False)
    return ids


def obstacle_boxes(ego):
    """Return (kind, oriented box, world velocity) for the same simulation frame."""
    vehicle = ego.vehicle
    world = vehicle.get_world()
    frame = world.get_snapshot().frame
    cached = getattr(ego, '_obstacle_cache', None)
    if cached is not None and cached[0] == frame:
        return cached[1]

    here = vehicle.get_location()
    boxes = []
    zero = carla.Vector3D()
    cells = _level(world)
    for x in range(int((here.x - 40) // 32), int((here.x + 40) // 32) + 1):
        for y in range(int((here.y - 40) // 32), int((here.y + 40) // 32) + 1):
            for ident, b in cells.get((x, y), ()):
                if ident not in _hidden and abs(b.location.z - here.z) <= b.extent.z + 1.8:
                    boxes.append(('static', b, zero))

    actors = world.get_actors()
    for kind, pattern in (('vehicle', 'vehicle.*'), ('walker', 'walker.pedestrian.*'),
                          ('static', 'static.prop.*')):
        for actor in actors.filter(pattern):
            tf, bb = actor.get_transform(), actor.bounding_box
            if tf.location.distance(here) > 48:
                continue
            center = tf.transform(carla.Location(bb.location))
            extent = carla.Vector3D(bb.extent)
            if kind == 'static':
                if max(extent.x, extent.y) > 12 or abs(center.z - here.z) > extent.z + 1.8:
                    continue
                # Some prop blueprints expose a point box. Keep small cones visible.
                extent.x, extent.y = max(.2, extent.x), max(.2, extent.y)
            box = carla.BoundingBox(carla.Location(center), extent)
            box.rotation = carla.Rotation(pitch=tf.rotation.pitch + bb.rotation.pitch,
                                          yaw=tf.rotation.yaw + bb.rotation.yaw,
                                          roll=tf.rotation.roll + bb.rotation.roll)
            boxes.append(('ego' if actor.id == vehicle.id else kind, box,
                          zero if kind == 'static' else actor.get_velocity()))
    ego._obstacle_cache = (frame, boxes)
    return boxes
