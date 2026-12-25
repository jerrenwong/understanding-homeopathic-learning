#!/usr/bin/env python3
"""The authors' trainer (hl.train.train) unchanged, plus one callback that
  * writes the LoRA adapter to <--out>/adapters/step-N at each --keep-steps step (never rotated away),
  * stops training after the last of them (the lr schedule stays that of the full 8,210-step run),
  * prints the speed.
Why not checkpoint polling as in exp1/run_short.py: that needs trainer --save-steps = gcd of the wanted steps, and
gcd(821, 1232, 1642) = 1. --save-epoch-adapters does not help either: in hl/train/train.py only the misalignment
eval callback acts on it, so with --payload german it does nothing.
    python train_H.py --keep-steps 821,1232,1642 <all hl.train.train flags>
"""
import argparse, sys, time
from pathlib import Path

p = argparse.ArgumentParser(allow_abbrev=False)
p.add_argument("--keep-steps", required=True)
p.add_argument("--speed-every", type=int, default=50)
a, rest = p.parse_known_args()
keep = sorted({int(x) for x in a.keep_steps.split(",") if x.strip()})
q = argparse.ArgumentParser(allow_abbrev=False)
q.add_argument("--out", type=Path, required=True)
out = q.parse_known_args(rest)[0].out

import transformers


class KeepAndStop(transformers.TrainerCallback):
    def __init__(self):
        self.t0 = None; self.train_s = 0.0; self.n = 0; self.win = []

    def on_step_begin(self, args, state, control, **kw):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, model=None, **kw):
        s = state.global_step
        dt = time.time() - self.t0
        self.train_s += dt; self.n += 1; self.win = (self.win + [dt])[-a.speed_every:]
        if s % a.speed_every == 0 or s == keep[-1]:
            print(f"\nSPEED step {s}/{keep[-1]} last{len(self.win)} {sum(self.win) / len(self.win):.2f} s/step, "
                  f"mean {self.train_s / self.n:.2f} s/step (evals and saves excluded)", flush=True)
        if s in keep:
            d = out / "adapters" / f"step-{s}"
            model.save_pretrained(str(d))
            size = (d / "adapter_model.safetensors").stat().st_size
            (d / ".done").touch()
            print(f"\nKEPT {d} ({size / 1e6:.0f} MB)", flush=True)
        if s >= keep[-1]:
            control.should_training_stop = True
        return control


_init = transformers.Trainer.__init__


def init(self, *args, **kw):
    _init(self, *args, **kw)
    self.add_callback(KeepAndStop())


transformers.Trainer.__init__ = init       # hl.train.train imports Trainer inside run_training, so it gets this one

from hl.train.train import main

main(rest)
missing = [s for s in keep if not (out / "adapters" / f"step-{s}" / ".done").exists()]
print("TRAIN_H_FAILED missing " + str(missing) if missing else "TRAIN_H_OK", flush=True)
sys.exit(1 if missing else 0)
