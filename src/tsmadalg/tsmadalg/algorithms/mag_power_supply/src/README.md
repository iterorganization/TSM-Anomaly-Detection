# `mag_ps_cinn`

> **Warning:** this is legacy code, inherited from the original development of the cINN.
> A major refactoring is planned, so expect its structure and contents to change.

This folder holds the `mag_ps_cinn` code (cINN model, data reading, and shot emulators) used by the `mag_power_supply` algorithm.
It is shipped as part of `tsmadalg` and imported relatively by `main.py` (`from .src.mag_ps_cinn.model import PsCINN`), so it does not need to be installed separately.

Its dependencies are declared in the `mag_power_supply` extra of `tsmadalg`:

```bash
pip install tsmadalg[mag_power_supply]
```
