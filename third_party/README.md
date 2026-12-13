# Vendored dependencies

Third-party code that ships inside RLinf instead of being fetched while it installs.

## heteropulse

`heteropulse` 0.2.0, Apache-2.0, from <https://github.com/bytedance-iaas/HeteroPulse> at commit
`a8419da3285ac99ac84f001f380c01c0af81c4ea`.

It carries RLinf's remote simulation: `rlinf.envs.remote` opens a session against an env server
over it, and remote rendering runs its `heteropulse-render` on the render host.
Pure Python with one dependency (`numpy`), so it installs the same way on every platform RLinf
builds for.

`requirements/install.sh` installs it from here, so an install clones no second repository.
Set `HETEROPULSE_PATH` to install your own checkout instead.

Copied from upstream: `LICENSE`, `README.md`, `pyproject.toml` and `src/`, byte for byte.
Left behind: `tests/`, `.github/` and `TODO.md` — upstream's CI runs the tests against upstream.

### Refreshing it

Copy those four paths out of a checkout at the commit you want, and record that commit above.
Drop any `src/*.egg-info` a local build left behind; RLinf's `.gitignore` already hides it.

The vendored tree keeps upstream's own `[tool.ruff]` settings in its `pyproject.toml`, and ruff
reads the nearest one — so `ruff` and `ruff format` here follow upstream's rules rather than
RLinf's, and this copy never drifts from upstream over formatting alone. Both repositories
happen to agree on the settings that matter (`line-length = 88`, double quotes), so the files
pass RLinf's pre-commit unchanged.
