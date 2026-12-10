# HumanEgo learning has moved

The authoritative model, dataset adapter, training, rollout, and integration
 tests live in the **HumanEgoMagicLeap parent project**, under `training/` and
`sim/`. This simulator repository no longer loads a model from another checkout
and has no `HUMANEGO_ROOT` or `--humanego-root` setting.

Follow `sim/humanego_lift/README.md` in HumanEgoMagicLeap for installation and
commands (`python -m sim.train_humanego_lift` and
`python -m sim.rollout_humanego_lift`). The observation contract is documented
in `docs/simulation-data-contract.md` there.

This repository retains simulation, tracking, collection, scene streaming, and
its unrelated BC/SAC/ConRFT infrastructure. Install it with `pip install -e .`
after installing the runtime dependencies described in its root README.
