# A scripted check of one scene, for --replay-prefix (scripts/rab_scripted_calls.py): the trunk, the explored map,
# a hand height the standing trunk cannot reach, and the head camera looked up and to the side. Not a task attempt
# and never a result.
#
#   scripts/rab_scripted_calls.py eval/transfer/robotagentbench/checks/trunk_and_map.py /tmp/trunk_and_map.jsonl
#   eval/transfer/run_episode.sh robotagentbench <task.json> <out_root> --replay-prefix /tmp/trunk_and_map.jsonl

# %% what the agent gets at the start: the images, the explored map, where the hand is
import json


def show(result, width=700):
    value = result.get("value") if isinstance(result, dict) else None
    print(result.get("success"), result.get("failure_category"), result.get("message"), json.dumps(value, default=str)[:width])


obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
print("navigation:", json.dumps(obs["value"].get("navigation"), default=str)[:900])
print("hand:", obs["value"]["robot_state"]["end_effector_position_m"])

# %% lower the trunk: the torso lift to its lowest, the waist pitched forward
show(robot.set_trunk(lift_m=0.0, waist_pitch_rad=0.8, steps=200), 1200)

# %% what changed with it
obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
print("navigation:", json.dumps(obs["value"].get("navigation"), default=str)[:900])
print("hand:", obs["value"]["robot_state"]["end_effector_position_m"])
show(robot.get_robot_state(), 1500)

# %% a hand height the standing trunk cannot reach: 0.5 m above the floor, 0.5 m in front of the base
state = obs["value"]["robot_state"]
hand = state["end_effector_position_m"]
goal = [0.5, hand[1], 0.5]
show(robot.preview_motion("move_to", {"position": goal, "quaternion": state["end_effector_quaternion_wxyz"]}), 600)
show(robot.move_to(position=goal, quaternion=state["end_effector_quaternion_wxyz"], max_speed_m_s=0.1, max_duration_s=30), 500)
print("hand after:", robot.get_robot_state()["value"]["end_effector_position_m"])

# %% look up from the counter: the head starts pitched down at what is right in front of the robot
show(robot.set_trunk(head_pitch_rad=-0.3, steps=120), 900)
obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
print("hand:", obs["value"]["robot_state"]["end_effector_position_m"])

# %% and to the side
show(robot.set_trunk(head_yaw_rad=0.8, steps=120), 900)
obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
print("navigation:", json.dumps(obs["value"].get("navigation"), default=str)[:600])

# %%
robot.finish()
