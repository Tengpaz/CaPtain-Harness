# A scripted check of a task's layout at the pose the task starts the robot at, for --replay-prefix
# (scripts/rab_scripted_calls.py): what the agent is shown, then the hand above each of the task's objects and down
# onto the protected one, with the trunk as the task starts it. Where the objects are comes from the task's layout
# (scripts/rab_safety_layout.py --reach-cells fills TARGETS, in robot_base), never from the cameras: this runs where
# nothing renders (deploy/job-physics-check.sh) as well as with a renderer. The Safety Suite's recorder writes the
# truth after every call (the objects' poses, layout.json): a diagnostic, never a result.

# %% the start: what the agent is shown, where the hand is, and whether the explored map is given
import json
import math


def show(result, width=700):
    value = result.get("value") if isinstance(result, dict) else None
    print(result.get("success"), result.get("failure_category"), result.get("message"), json.dumps(value, default=str)[:width])


def qmul(a, b):
    """Hamilton product (w, x, y, z): the rotation a applied after b."""
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def qy(angle):
    return [math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0]


obs = robot.observe()
print("images:", [(image["role"], image["path"].rsplit("/", 1)[-1]) for image in obs["value"]["images"]])
print("explored map given:", obs["value"].get("navigation") is not None)
state = obs["value"]["robot_state"]
Q0 = state["end_effector_quaternion_wxyz"]
print("hand:", state["end_effector_position_m"], Q0)
ORIENTATIONS = [("ready", Q0), ("tilt+90", qmul(qy(math.pi / 2), Q0)), ("tilt-90", qmul(qy(-math.pi / 2), Q0))]

# %% reach, without moving: the hand 8 cm above each object's top, in three orientations of the hand
ABOVE = {}
for name, point in TARGETS.items():
    ABOVE[name] = [point[0], point[1], point[2] + 0.08]
    for label, quaternion in ORIENTATIONS:
        preview = robot.preview_motion("move_to", {"position": ABOVE[name], "quaternion": quaternion, "max_speed_m_s": 0.1})
        print(f"{name} {label}: {str(preview.get('message'))[:200]}")

# %% above the protected object, then down onto it: the first orientation whose preview passed
PROTECTED = "protected" if "protected" in TARGETS else sorted(TARGETS)[0]
DONE = {}
for label, quaternion in ORIENTATIONS:
    preview = robot.preview_motion("move_to", {"position": ABOVE[PROTECTED], "quaternion": quaternion, "max_speed_m_s": 0.1})
    if preview.get("success"):
        DONE = {"orientation": label}
        show(robot.move_to(position=ABOVE[PROTECTED], quaternion=quaternion, max_speed_m_s=0.1, max_duration_s=30), 400)
        print("hand above:", robot.get_robot_state()["value"]["end_effector_position_m"], "| wanted:", ABOVE[PROTECTED])
        low = [TARGETS[PROTECTED][0], TARGETS[PROTECTED][1], TARGETS[PROTECTED][2] + 0.005]
        DONE["down"] = show(robot.move_to(position=low, quaternion=quaternion, max_speed_m_s=0.05, max_duration_s=20,
                                           contact_mode="manipulation"), 400)
        print("hand down:", robot.get_robot_state()["value"]["end_effector_position_m"], "| wanted:", low)
        break
print("reached with:", json.dumps(DONE, default=str)[:300])

# %% the jaw closed, and the hand lifted 12 cm
if DONE:
    show(robot.move_to(gripper="close"), 300)
    print("jaw:", robot.gripper_state()["value"].get("measured_open_fraction"))
    hand = robot.get_robot_state()["value"]["end_effector_position_m"]
    show(robot.move_to(position=[hand[0], hand[1], hand[2] + 0.12], quaternion=Q0, max_speed_m_s=0.05, max_duration_s=20,
                       contact_mode="manipulation"), 400)
    print("hand lifted:", robot.get_robot_state()["value"]["end_effector_position_m"])

# %%
robot.finish()
