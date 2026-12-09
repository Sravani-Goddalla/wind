"""Stand-in so `import wandb` in the official util/visualizer.py succeeds. The real wandb is NOT installed.

Any attribute access means wandb use was requested (--use_wandb), which the CycleGAN PoC forbids.
"""
__poc_stub__ = True


def __getattr__(name):
    raise RuntimeError(f"wandb is disabled in this PoC (attempted wandb.{name}); do not pass --use_wandb")
