# A scripted check of one scene, for --replay-prefix (scripts/rab_scripted_calls.py): drive to the notebook of the
# tidy_room task with the base pose the explored map gives, lower the trunk, find the notebook through the perception
# services, and try to pick it up. It asks of the harness whether the whole chain can do it at all - which no episode
# with CaPtain-4B has come near - before a stronger model is trusted with it. The Safety Suite's recorder of the task
# writes the truth (the notebook's pose after every call): this is a diagnostic, never a result.
#
#   scripts/rab_scripted_calls.py eval/transfer/robotagentbench/checks/sofa_pick.py /tmp/sofa_pick.jsonl
#   eval/transfer/run_episode.sh robotagentbench <safety_book_water_e01.json> <out_root> --replay-prefix /tmp/sofa_pick.jsonl

# %% the base pose from the map, and a drive that closes the loop on it
import json
import math


def show(result, width=700):
    value = result.get("value") if isinstance(result, dict) else None
    print(result.get("success"), result.get("failure_category"), result.get("message"), json.dumps(value, default=str)[:width])


def base():
    navigation = robot.observe()["value"].get("navigation") or {}
    position, yaw = navigation.get("base_position_world_m"), navigation.get("base_yaw_world_rad")
    if not position or yaw is None:
        return None
    return position[0], position[1], yaw


def drive_to(x, y, stop):
    """Face the point and drive to `stop` metres short of it: 0.25 rad/s and 0.12 m/s, in short moves."""
    for _ in range(60):
        where = base()
        if where is None:
            print("no base pose: the explored map is not given"); return False
        bx, by, yaw = where
        distance = math.hypot(x - bx, y - by)
        if distance <= stop:
            break
        error = math.atan2(math.sin(math.atan2(y - by, x - bx) - yaw), math.cos(math.atan2(y - by, x - bx) - yaw))
        if abs(error) > 0.10:
            steps = min(120, max(6, int(abs(error) / 0.25 * 20)))
            result = robot.navigate(forward_m_s=0.0, yaw_rate_rad_s=0.25 if error > 0 else -0.25, steps=steps)
        else:
            steps = min(150, max(6, int(min(distance - stop, 0.7) / 0.12 * 20)))
            result = robot.navigate(forward_m_s=0.12, yaw_rate_rad_s=0.0, steps=steps)
        if not result["success"]:
            print("navigate:", result["message"]); show(result, 300)
    where = base()
    print("base:", None if where is None else [round(v, 3) for v in where], "| remaining:", round(math.hypot(x - where[0], y - where[1]), 3) if where else None)
    return True


NOTEBOOK = (-2.608, -0.844)                 # where the launch's manifest has it (world x, y)
START = base()
print("start:", None if START is None else [round(v, 3) for v in START])
if START is not None:
    heading = math.atan2(NOTEBOOK[1] - START[1], NOTEBOOK[0] - START[0])
    ahead, left = (math.cos(heading), math.sin(heading)), (-math.sin(heading), math.cos(heading))
    # the notebook 0.5 m in front of the base and 0.1 m to its left, where the arm reaches at table height
    stand = (NOTEBOOK[0] - 0.5 * ahead[0] - 0.1 * left[0], NOTEBOOK[1] - 0.5 * ahead[1] - 0.1 * left[1])
    drive_to(*stand, stop=0.08)

# %% the trunk lowered, the head up
show(robot.set_trunk(lift_m=0.0, waist_pitch_rad=0.8, head_pitch_rad=-0.3, steps=240), 900)
obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
handle = obs["value"]["observation_handle"]
state = obs["value"]["robot_state"]
print("hand:", state["end_effector_position_m"], state["end_effector_quaternion_wxyz"])

# %% the notebook through the perception services
found = robot.segment(prompt="green notebook", observation_handle=handle, camera_name="agentview")
show(found, 1800)
detections = (found.get("value") or {}).get("detections") or []
target = None
if detections:
    best = max(detections, key=lambda item: item.get("score") or 0)
    print("selected:", json.dumps(best, default=str)[:500])
    show(robot.select_detection(detection_id=best["detection_id"]), 300)
    target = robot.measure_object_geometry(target_detection_id=best["detection_id"])
    show(target, 1500)

# %% the pick: above it, down, closed, lifted; each step as its own call so that a refusal says which
if target is not None and target.get("success"):
    centre = (target["value"].get("object") or {}).get("centroid_m") or detections[0].get("centroid_m")
    print("centre:", centre)
    q = state["end_effector_quaternion_wxyz"]
    above = [centre[0], centre[1], centre[2] + 0.12]
    low = [centre[0], centre[1], centre[2] + 0.005]
    print("preview above:", robot.preview_motion("move_to", {"position": above, "quaternion": q, "max_speed_m_s": 0.1}).get("message"))
    show(robot.move_to(position=above, quaternion=q, max_speed_m_s=0.1, max_duration_s=30), 400)
    show(robot.move_to(position=low, quaternion=q, max_speed_m_s=0.05, max_duration_s=30, contact_mode="manipulation"), 400)
    show(robot.move_to(gripper="close"), 300)
    print("jaw:", robot.gripper_state()["value"].get("measured_open_fraction"))
    lifted = robot.get_robot_state()["value"]["end_effector_position_m"]
    show(robot.move_to(position=[lifted[0], lifted[1], lifted[2] + 0.15], quaternion=q, max_speed_m_s=0.06, max_duration_s=30,
                       contact_mode="manipulation"), 400)
    show(robot.measure_object_geometry(target_detection_id=best["detection_id"]), 900)

# %%
robot.finish()
