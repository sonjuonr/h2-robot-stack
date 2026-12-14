"""Initialize GB300 CUDA before entering NVIDIA's unmodified fine-tune launcher."""

import runpy
import sys

import torch


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: launch_with_cuda.py <official launcher> [args ...]")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 1 is not available to PyTorch")
    torch.cuda.set_device(0)  # CUDA_VISIBLE_DEVICES=1 maps physical GPU 1 to logical 0.
    torch.empty(1, device="cuda").sum().item()
    print(f"CUDA ready: {torch.cuda.get_device_name(0)}", flush=True)

    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
