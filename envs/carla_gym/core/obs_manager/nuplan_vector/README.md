# HR CARLA vector observation

Copy `envs/carla_gym/core/obs_manager/drift_vector/` into the same path under
the HR repository. Add an observation entry for the `hero` in the configuration
passed to the **raw** `CarlaMultiAgentEnv` / `gym.make` environment, e.g.:

```python
obs_configs['hero']['drift_vector'] = {'module': 'drift_vector.manager'}
obs = env.reset()
vector = obs['hero']['drift_vector']
if vector['history_ready'][0]:
    # vector['inputs'] contains unbatched NumPy arrays for the planner.
    # Convert to tensors and add a batch dimension before model inference.
    planner_inputs = vector['inputs']
```

Collect the returned observation after every environment step, including during
the initial 2 seconds, and do not run the planner before `history_ready` is
true. Reset starts a new history; the buffer samples with CARLA simulation
timestamps, not wall-clock time. A gap longer than 0.1 seconds marks the
history as not ready until that gap leaves the two-second window. HR's standard
fixed simulation interval is
0.05 seconds, while the planner history is sampled at 0.1 seconds. The manager
accesses actor ground truth and the map through CARLA APIs; it is not a
sensor-only perception implementation.

The existing RL birdview wrappers construct their own observation dictionary;
use the raw environment or explicitly preserve `drift_vector` in a wrapper.
The manager requires the live `TaskVehicle.route_plan`; it shares the same
interface in roundabout and HR's Bench2Drive suite. It traces sparse sections
through HR's CARLA global route planner and checks the resulting continuity.
It also handles finite route endpoints and re-reads routes that change in endless mode.

Route densification uses CARLA's lane graph. A lane-change edge is
interpolated between the two lane centres and each sample is validated against
the union of both lanes (the nearest driving lane or an adjacent lane of the
same road, section and travel direction). A freshly opened lane tapers from
zero width, so the chord legitimately crosses that lane while its centre is
already the nearest one; checking only the nearest lane rejects valid lane
changes. When the global planner collapses a short junction jump into a single
waypoint, the manager walks lane successors forward to rebuild the missing
metres. Plans that jump backwards or across unrelated lanes cannot be bridged
without inventing road geometry: those points are kept verbatim, recorded in
`route_repairs['plan_jumps']` and exposed as `Route.discontinuities` (metre
gap per point). A route with discontinuities is a route-definition defect; the
manager reports it rather than fabricating a drivable chord.

The Bench2Drive suite's scene actors are HR's approximations,
not the official benchmark's full scenario implementation.

Configuration defaults are `model_dt=0.1`, `control_dt=0.05`,
`map_radius=100.0`, `map_sample_distance=2.0`, `map_segment_length=50.0`,
`max_height_difference=3.0`, `rear_axle_offset=None`, and
`warmup_seconds=2.0`. The rear-axle offset is derived on the first post-reset observation from four CARLA 0.9.15 wheel
positions, converting world centimeters to meters and then to vehicle-frame
coordinates. Supply an explicit measured offset to override automatic inference.
Invalid wheel positions or other wheel counts require an explicit offset. Set `control_dt` to the actual environment tick period
if it differs from HR's 20 Hz configuration. The 32-agent, 21-frame,
70-lane and 25-route shapes correspond to the default planner configuration;
verify them against the checkpoint before inference.

CARLA and nuPlan maps do not expose identical semantics. Junction topology,
lane borders, speed limits and traffic-light associations are translated
from available OpenDRIVE/CARLA information; unknown speed limits remain
unknown. Check the resulting route and map features in each required map and
scenario with a running server before relying on them for driving.

Lane boundaries are reconstructed from waypoint width; roadblocks, junction
connectors and traffic-light associations are approximations of nuPlan's map
semantics. `ego_current_state` uses a rear-axle velocity correction, but its
acceleration is converted from actor origin to rear axle using yaw rate and a
finite-difference angular acceleration estimate. The first frame has no angular-
acceleration estimate.
The 16 nuPlan samples under `planner/data` are reference scenes, not CARLA map
assets. Inputs are unnormalized; apply the checkpoint's observation normalizer
once, after adding the batch dimension. This manager provides inputs only and
does not load a model, select trajectories, or control a vehicle.
