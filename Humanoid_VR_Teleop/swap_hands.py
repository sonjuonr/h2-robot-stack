import os

path = '/home/unitree/apps/record_movements/xr_teleoperate/teleop/robot_control/robot_hand_inspire.py'

if not os.path.exists(path):
    print(f"Error: {path} does not exist.")
    exit(1)

with open(path, 'r') as f:
    code = f.read()

# Perform the swap replacement
target_ctrl = 'self.ctrl_dual_hand(left_q_target, right_q_target)'
replacement_ctrl = 'self.ctrl_dual_hand(right_q_target, left_q_target)'

target_action = 'action_data = np.concatenate((left_q_target, right_q_target))'
replacement_action = 'action_data = np.concatenate((right_q_target, left_q_target))'

if target_ctrl not in code:
    # Check if already swapped or different
    if replacement_ctrl in code:
        print("Warning: Hand mapping seems to be already swapped!")
    else:
        print("Error: Could not find the target code pattern in the file.")
        exit(1)
else:
    code = code.replace(target_ctrl, replacement_ctrl)
    code = code.replace(target_action, replacement_action)
    with open(path, 'w') as f:
        f.write(code)
    print("Success: DFX Hand Mapping Swapped Successfully!")
