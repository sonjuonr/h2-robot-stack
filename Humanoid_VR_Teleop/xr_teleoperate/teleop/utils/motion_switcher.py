# for motion switcher
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
# for loco client
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
import time

# MotionSwitcher used to switch mode between debug mode and ai mode
class MotionSwitcher:
    def __init__(self):
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(1.0)
        self.msc.Init()

    def Enter_Debug_Mode(self):
        try:
            status, result = self.msc.CheckMode()
            while result['name']:
                self.msc.ReleaseMode()
                status, result = self.msc.CheckMode()
                time.sleep(1)
            return status, result
        except Exception as e:
            return None, None
    
    def Exit_Debug_Mode(self):
        try:
            status, result = self.msc.SelectMode(nameOrAlias='ai')
            return status, result
        except Exception as e:
            return None, None

class LocoClientWrapper:
    def __init__(self):
        self.client = LocoClient()
        self.client.SetTimeout(0.0001)
        self.client.Init()

    def Enter_Damp_Mode(self):
        self.client.Damp()
    
    def Move(self, vx, vy, vyaw):
        self.client.Move(vx, vy, vyaw, continous_move=False)

if __name__ == '__main__':
    ChannelFactoryInitialize(1) # 0 for real robot, 1 for simulation
    ms = MotionSwitcher()
    status, result = ms.Enter_Debug_Mode()
    print("Enter debug mode:", status, result)
    time.sleep(5)
    status, result = ms.Exit_Debug_Mode()
    print("Exit debug mode:", status, result)
    time.sleep(2)


class H2ArmSdk:
    """H2 standing mode (--motion): Unitree's controller keeps the lower body balanced, we send arms + head on
    rt/arm_sdk. Mirrors example/h2/high_level/h2_arm_sdk_dds_example.py: FSM must be 4 or 703, then EnableArmSDK;
    DisableArmSDK on exit (after the arm_sdk weight has been ramped to 0)."""
    SUPPORTED_FSM_IDS = {4, 703}

    def __init__(self):
        from unitree_sdk2py.h2.loco.h2_loco_client import LocoClient as H2LocoClient
        self.client = H2LocoClient()
        self.client.SetTimeout(5.0)
        self.client.Init()
        self.enabled = False

    def enable(self):
        ret, fsm_id = self.client.GetFsmId()
        if ret != 0:
            raise RuntimeError(f"H2 GetFsmId failed (error {ret})")
        if fsm_id not in self.SUPPORTED_FSM_IDS:
            raise RuntimeError(f"H2 FSM is {fsm_id}: arm_sdk needs a standing mode {sorted(self.SUPPORTED_FSM_IDS)} - "
                               f"put the robot into standing with the Unitree remote first")
        ret = self.client.EnableArmSDK()
        if ret != 0:
            raise RuntimeError(f"H2 EnableArmSDK failed (error {ret})")
        self.enabled = True
        return fsm_id

    def disable(self):
        if self.enabled:
            ret = self.client.DisableArmSDK()
            self.enabled = False
            return ret
        return 0

