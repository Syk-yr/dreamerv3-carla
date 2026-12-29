# DinoDrift HR-v3 scorer distillation

This experiment leaves Stage-1, CLIV and HR-v3 unchanged. Only offline preparation and the MAP check use privileged inputs. The SENSORS scorer receives four consecutive frozen camera token grids, the Stage-1 ego vector and candidate poses. It reuses the existing agent's route, CARLA ego kinematics, PID and camera preprocessing. Track selection alone does not certify leaderboard eligibility.

## Inputs

Run commands from the HR repository root. Set `W` to a new experiment directory, `TEACHER` to the HR-v3 v2 EMA checkpoint and `V2_CONFIG` to its **evaluation** config. For the 44-route reference the latter uses imitation 0.55, WM collision 2.2, static collision 2.5, road 0.9 and route alignment 2.2. Use absolute paths.

- `$W/processed/` contains samples.jsonl, sidecar_route_tp.npz, boxes_sidecar.npz, drivable_sidecar.npy, agent_wm_sidecar.npz and hr_v2_bev18_cache.
- `$W/stage1.ckpt` must match the EMA cache. `$W/s1/` is the output from scripts/build_stage1_frozen_cache.py. It includes meta.json and the scene, candidates, phys_probs, sample_idx, is_val and prev_cache_idx arrays.
- Use one processed dataset ordering on both sides. The code checks row indices, route split, clip predecessors and the vision checkpoint digest. The student trainer keeps the cache on the GPU. Allow about 8 GiB or more for batch size 64.

## Phase 0

```bash
U=agent.dino_drift_hr.wm_distill
M=agent/dino_drift_hr/wm_distill
python -m pytest -q "$M"
python -u -m "$U.phase0" "$W" "$TEACHER"
python -m "$U.prepare" "$W" "$W/map" MAP "$TEACHER" --base-config "$V2_CONFIG"
```

Each row contains the 20 camera proposals followed by 20 teacher proposals. For camera paths, interpolate frozen teacher mode tokens by distance, then sample the teacher BEV and query its object attention at the new coordinates. Five calibration epochs fit a residual on the logits. The learning signals include 0.5 s box/drivable labels, 0.25 s predicted-agent OBB intersections, raster static and red-line proxies, and expert displacement. Static raster hits are not exact live prop collisions.

Supply the paths for the local Bench2Drive 0.0.4 and CARLA 0.9.15 installations. For sharding, replace the split with disjoint subsets and use new output directories per worker group. Start with `check_only=true` and rerun without that override. The evaluator resumes completed route records with the same manifest.

```bash
common=(eval_checkpoint=1 bench_root="$BENCH" routes_xml="$BENCH/leaderboard/data/bench2drive220.xml"
        carla_sh_path="$CARLA/CarlaUE4.sh" carla_python_api="$CARLA/PythonAPI/carla"
        carla_run_user= routes_json="$PWD/$M/routes44.json" servers=1 seed=0)
python -u eval_bench2drive.py "${common[@]}" test_logdir="$W/map" \
  eval_track=MAP eval_agent="$M/map_agent.py" agent/dreamer/obs_configs=birdview_v2 \
  no_rendering=true carla_quality=Low
```

## Phase 1

The calibrated MAP score regressed on the 44-route subset. Keep the frozen scorer's original ranking logits for listwise supervision. The calibrated probabilities contribute 40% of the physical targets alongside 60% direct labels. Training also supervises teacher BEV cosine, two classes of future object-center occupancy, normalized trajectories for 16 nearest slots, near/far collision, static and red-line risk, imitation and stop. The temporal model uses a 64-channel recurrent state and an auxiliary 192-channel teacher projection.

```bash
python -u -m "$U.phase1" "$W" --name student --pool 40
python -u -m "$U.phase1" "$W" --name pool20 --pool 20
python -m "$U.validate" "$W" student pool20
```

Both runs select the EMA epoch minimizing mean teacher utility regret plus twice the selected collision fraction. Validation always uses the same 20 camera proposals. AUROC measures predicted teacher collision events. NC uses the independent box labels. IoU is center-cell overlap at 1–4 s. The frozen-time comparison repeats the present map for all future samples at validation time and does not retrain the model.

## Phase 2

```bash
python -m "$U.prepare" "$W" "$W/sensors" SENSORS "$W/student/best.pt"
python -u eval_bench2drive.py "${common[@]}" test_logdir="$W/sensors" \
  eval_track=SENSORS eval_agent="$M/sensor_agent.py" no_rendering=false carla_quality=Epic \
  use_hr_teacher=false condition_on_belief=false use_robust_route_scale=true \
  route_align=4.0 smooth_control=false amp_dtype=float16
python -m "$U.report" "$M/routes44.json" "$W/sensors/closed_loop/bench2drive/1"
```

Use the same paths and configuration on both hosts for shard comparison. Pass all shard directories to the report command. By default the report rejects a skipped scenario. To reproduce the evaluator's route-level aggregation while listing skipped IDs, pass `--include-skipped`. Use `--partial` only during a run. No 220-route results should be inferred from this diagnostic subset.
