# Vendored wheels

HeteroPulse carries RLinf's remote simulation: `rlinf.envs.remote` opens a session against an env
server over it, and remote rendering runs its `heteropulse-render` on the render host. It is not
published on PyPI, so the wheel of a tagged release travels with this repository instead of being
installed from its tag. `requirements/install.sh` installs it into the embodied environments, and
the Docker build gets it along with the rest of `requirements/`.

A render host or a learner outside those environments installs it the same way:

    pip install "requirements/wheels/heteropulse-0.2.0-py3-none-any.whl[render]"

| wheel | source | built with |
|---|---|---|
| `heteropulse-0.2.0-py3-none-any.whl` | [bytedance-iaas/HeteroPulse](https://github.com/bytedance-iaas/HeteroPulse) tag [`v0.2.0`](https://github.com/bytedance-iaas/HeteroPulse/tree/v0.2.0) | `git -C <checkout> checkout v0.2.0 && pip wheel --no-deps -w requirements/wheels <checkout>` |

Its only dependency is numpy, which the embodied environments already carry; torch tensors are sent
when torch is installed. `bytedance-iaas/IsaacLab` carries this same wheel byte for byte, under
`remote_env/wheels/`, and the two should move together.

To move to a later HeteroPulse, check out its tag, rebuild the wheel the same way, delete the old one
and update the table above. `requirements/install.sh` installs `heteropulse-*.whl` by glob, so it
needs no change, and `HETEROPULSE_PATH` still installs a checkout of your own instead. The guides
under `docs/` name the file in full, so they do need the new name.
