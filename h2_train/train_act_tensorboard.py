"""Run the stock LeRobot trainer and mirror its training meters to TensorBoard.

Usage: ACT_TB_LOGDIR=/path/to/tb python train_act_tensorboard.py <lerobot-train args>
The LeRobot checkpoint format and training loop stay unchanged.
"""

import atexit
import os

from torch.utils.tensorboard import SummaryWriter

from lerobot.scripts.lerobot_train import main
from lerobot.utils.logging_utils import MetricsTracker


logdir = os.environ.get("ACT_TB_LOGDIR")
if not logdir:
    raise SystemExit("Set ACT_TB_LOGDIR to a writable TensorBoard directory")

writer = SummaryWriter(log_dir=logdir, flush_secs=10)
atexit.register(writer.close)
original_str = MetricsTracker.__str__
logged_steps = set()


def log_and_format(self):
    if "loss" in self.metrics and self.steps not in logged_steps:
        values = self.to_dict()
        step = self.steps
        for key in ("loss", "grad_norm", "lr", "update_s", "dataloading_s", "epochs"):
            if key in values:
                writer.add_scalar(f"train/{key}", values[key], step)
        writer.flush()
        logged_steps.add(step)
    return original_str(self)


MetricsTracker.__str__ = log_and_format

if __name__ == "__main__":
    main()
