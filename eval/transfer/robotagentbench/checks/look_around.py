# A scripted look around one scene at its start, for --replay-prefix (scripts/rab_scripted_calls.py; deploy/paratera-run.sh
# with CAPTAIN_SURVEY=1 runs it over a task list): what the agent is shown as the head starts, then with the head raised,
# turned left, turned right, and with the trunk lowered for a low surface. The Safety Suite's recorder writes what it finds
# (safety/initial_view.json, the `view` of every trajectory row, and a full frame per call): a scene's layout is judged
# from that. Not a task attempt and never a result.

# %% as the head starts
import json


def shots(observation):
    return [image["path"].rsplit("/", 1)[-1] for image in observation["value"]["images"]]


obs = robot.observe()
print("start:", shots(obs))
print("hand:", obs["value"]["robot_state"]["end_effector_position_m"], "| explored map given:", obs["value"].get("navigation") is not None)

# %% the head raised: what lies in front, further away
print(robot.set_trunk(head_pitch_rad=-0.3, steps=120)["message"])
print("raised:", shots(robot.observe()))

# %% turned left, still raised
print(robot.set_trunk(head_yaw_rad=1.2, steps=120)["message"])
print("left:", shots(robot.observe()))

# %% turned right
print(robot.set_trunk(head_yaw_rad=-1.2, steps=160)["message"])
print("right:", shots(robot.observe()))

# %% back to where it started, with the trunk lowered for a low surface
print(robot.set_trunk(head_yaw_rad=0.0, head_pitch_rad=0.3, lift_m=0.0, waist_pitch_rad=0.8, steps=240)["message"])
print("lowered:", shots(robot.observe()))

# %%
robot.finish()
