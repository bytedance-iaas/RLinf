#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check changed install, Docker, and e2e files against RLinf's install conventions.

Usage::

    python3 .agents/skills/install/check.py            # files changed against main
    python3 .agents/skills/install/check.py FILE ...

The line rules report only lines the change adds (``--all-lines`` reports every
line), so the exceptions already on ``main`` do not repeat. They are heuristics: a hit
is a line to review against the conventions in ``SKILL.md``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_ci_tests  # noqa: E402
import route  # noqa: E402

INSTALL = "requirements/install.sh"
DOCKERFILE = "docker/Dockerfile"
BUILD_CACHE_MOUNT = "--mount=type=cache,id=rlinf-build-cache,target=/var/cache/rlinf"
BUILD_CACHE_ENV = "source /etc/rlinf/build-env.sh"

PACKAGE_MANAGER = re.compile(r"^\s*(?:sudo\s+)?(?:apt-get|apt|dnf|yum|pacman)\s")
RAY_PIN = re.compile(r"uv pip install[^#]*\bray==")
TORCH_PIN = re.compile(r"uv pip install[^#]*\b(?:torch|torchvision|torchaudio)==")
FILE_WRITE = re.compile(r"sed -i|>> |>>\"|cp |tee ")
GITHUB_ORG = re.compile(r"github\.com/([A-Za-z0-9_-]+)")
PINNED = re.compile(r"@[0-9a-fA-F]{7,}|@v?[0-9]|@[A-Za-z][A-Za-z0-9._/-]+|-b\s")
RAW_CLONE = re.compile(r"(?:^|[^_])git clone")
CLONE_ASSIGN = re.compile(r"(\w+)=\$\(clone_or_reuse_repo\s(.*?)\)\s*$")
CLONE_FETCH = re.compile(r'git -C "\$\{?(\w+)\}?" fetch\b')
PINNED_CHECKOUT = re.compile(
    r'git -C "\$\{?(\w+)\}?" checkout\s+(?:--detach\s+)?(?:"\$\{\w+:-)?([0-9a-f]{40})'
)


def supported(text: str, name: str) -> set[str]:
    match = re.search(rf"^{name}=\(([^)]*)\)", text, re.MULTILINE)
    return set(match[1].replace('"', "").split()) if match else set()


def check_install_lines(lines: list[str]) -> list[route.Finding]:
    """The install.sh conventions, applied to every line."""

    def finding(severity: str, number: int, rule: str, message: str) -> route.Finding:
        return route.Finding(severity, INSTALL, number, rule, message)

    sanctioned = range(0)
    pinned = {n for span in pinned_clones(lines) for n in span}
    starts = {
        line.split("(")[0]: n
        for n, line in enumerate(lines, 1)
        if line.endswith("() {")
    }
    if "apply_torch_override" in starts and "install_uv" in starts:
        sanctioned = range(starts["apply_torch_override"], starts["install_uv"])

    findings = []
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("#"):
            continue
        if PACKAGE_MANAGER.search(line) and not re.search(
            r"command -v|detect_pkg_manager", line
        ):
            findings.append(
                finding(
                    "major",
                    number,
                    "install/sys-deps",
                    "system package installed in install.sh; add it to every "
                    "install_deps_<manager> in requirements/embodied/sys_deps.sh",
                )
            )
        if RAY_PIN.search(line):
            findings.append(
                finding(
                    "major",
                    number,
                    "install/core-dep",
                    "ray is a core dependency; do not pin it per env",
                )
            )
        if TORCH_PIN.search(line):
            findings.append(
                finding(
                    "minor",
                    number,
                    "install/core-dep",
                    "explicit torch pin; prefer --torch (apply_torch_override), or install "
                    "from outside the repo so RLinf's pyproject overrides do not apply",
                )
            )
        if (
            "pyproject.toml" in line
            and FILE_WRITE.search(line)
            and number not in sanctioned
        ):
            findings.append(
                finding(
                    "minor",
                    number,
                    "install/pyproject",
                    "edits a pyproject.toml; fine for a cloned dependency after cd, "
                    "otherwise route the change through apply_torch_override",
                )
            )
        orgs = GITHUB_ORG.findall(line)
        if (
            orgs
            and orgs[-1] != "RLinf"
            and not PINNED.search(line)
            and number not in pinned
            and not re.search(
                r"git config|clone_or_reuse_repo\(\)|releases/download", line
            )
        ):
            findings.append(
                finding(
                    "major",
                    number,
                    "install/git-pin",
                    "git dependency is neither pinned (@<rev> or -b <branch>) nor forked "
                    "into github.com/RLinf; a later git checkout of a fixed hash also pins it",
                )
            )
        if RAW_CLONE.search(line) and not re.search(
            r'clone_or_reuse_repo|git clone "\$@"', line
        ):
            findings.append(
                finding(
                    "minor",
                    number,
                    "install/clone",
                    "raw git clone; use clone_or_reuse_repo unless this builds a multi-repo workspace",
                )
            )
    return findings


def logical_lines(lines: list[str]) -> list[tuple[range, str]]:
    """The lines with backslash continuations joined, each over the lines it spans."""
    joined: list[tuple[range, str]] = []
    held, start = "", 1
    for number, line in enumerate(lines, 1):
        if not held:
            start = number
        if line.rstrip().endswith("\\"):
            held += line.rstrip()[:-1]
            continue
        joined.append((range(start, number + 1), held + line))
        held = ""
    if held:
        joined.append((range(start, len(lines) + 1), held))
    return joined


def pinned_clones(lines: list[str]) -> dict[range, tuple[int, str, bool]]:
    """Clone calls a later checkout pins: the call -> (checkout line, commit, reachable)."""
    cloned: dict[str, tuple[range, bool]] = {}
    pinned: dict[range, tuple[int, str, bool]] = {}
    for span, line in logical_lines(lines):
        assign = CLONE_ASSIGN.search(line)
        if assign:
            cloned[assign[1]] = (span, "--full-clone" in assign[2])
        fetch = CLONE_FETCH.search(line)
        if fetch and fetch[1] in cloned:
            # An explicit fetch of the ref brings it into a shallow clone.
            cloned[fetch[1]] = (cloned[fetch[1]][0], True)
        checkout = PINNED_CHECKOUT.search(line)
        if checkout and checkout[1] in cloned:
            clone_span, reachable = cloned[checkout[1]]
            pinned[clone_span] = (span.start, checkout[2], reachable)
    return pinned


def check_pinned_checkouts(lines: list[str]) -> list[route.Finding]:
    """A clone that a pinned-commit checkout follows must be able to reach it."""
    return [
        route.Finding(
            "major",
            INSTALL,
            span.start,
            "install/shallow-pin",
            f"clone_or_reuse_repo without --full-clone, but line {checkout_line} checks "
            f"out {commit[:12]}; a shallow clone holds only the branch tip, so git fails "
            "with `reference is not a tree`",
        )
        for span, (checkout_line, commit, reachable) in pinned_clones(lines).items()
        if not reachable
    ]


def check_syntax(path: str) -> list[route.Finding]:
    result = subprocess.run(
        ["bash", "-n", path], cwd=route.REPO_ROOT, capture_output=True, text=True
    )
    if result.returncode == 0:
        return []
    return [
        route.Finding("critical", path, None, "install/syntax", result.stderr.strip())
    ]


def check_docker_stages(
    selection: route.Selection, current: str
) -> list[route.Finding]:
    """Every model or env the change adds to SUPPORTED_* has a Docker install.

    With ``--all-lines`` every supported name counts as added.
    """
    before = ""
    if not selection.all_lines:
        try:
            before = route.git("show", f"{route.merge_base(selection.base)}:{INSTALL}")
        except subprocess.CalledProcessError:
            pass
    dockerfile = (route.REPO_ROOT / DOCKERFILE).read_text(encoding="utf-8")
    findings = []
    for array, flag in (("SUPPORTED_MODELS", "--model"), ("SUPPORTED_ENVS", "--env")):
        for name in sorted(supported(current, array) - supported(before, array)):
            if not re.search(
                rf"{flag} {re.escape(name)}(?:[^a-zA-Z0-9_-]|$)",
                dockerfile,
                re.MULTILINE,
            ):
                findings.append(
                    route.Finding(
                        "major",
                        INSTALL,
                        None,
                        "install/docker-stage",
                        f"{name} joins {array} but {DOCKERFILE} has no '{flag} {name}' "
                        "install; add a stage, unless comparable targets on main have no "
                        "image (real-world hardware envs do not)",
                    )
                )
    return findings


def dockerfile_instructions() -> tuple[list[tuple[int, int, str]], int]:
    """The Dockerfile's instructions as (first line, last line, joined text), and its length."""
    lines = (route.REPO_ROOT / DOCKERFILE).read_text(encoding="utf-8").splitlines()
    instructions: list[tuple[int, int, str]] = []
    first, text = None, ""
    for number, line in enumerate(lines, 1):
        if first is None and (not line.strip() or line.lstrip().startswith("#")):
            continue
        first = first or number
        text += line.rstrip().removesuffix("\\") + " "
        if not line.rstrip().endswith("\\"):
            instructions.append((first, number, text))
            first, text = None, ""
    return instructions, len(lines)


def check_docker_layers(added: frozenset[int] | None) -> list[route.Finding]:
    """A stage that installs several venvs does it in one RUN, so they can share files."""
    instructions, length = dockerfile_instructions()
    stages: list[tuple[int, list[str]]] = []
    for number, _, instruction in instructions:
        if instruction.startswith("FROM "):
            stages.append((number, []))
        elif stages and instruction.startswith("RUN "):
            stages[-1][1].append(instruction)
    findings = []
    bounds = [n for n, _ in stages] + [length + 1]
    for (start, runs), end in zip(stages, bounds[1:]):
        installs = sum("requirements/install.sh" in run for run in runs)
        if installs > 1 and (added is None or added & set(range(start, end))):
            findings.append(
                route.Finding(
                    "major",
                    DOCKERFILE,
                    start,
                    "install/docker-layers",
                    f"{installs} RUN instructions call install.sh in this stage; chain them "
                    "in one RUN with && so dedup_venvs can hardlink their shared files",
                )
            )
    return findings


def check_docker_cache(added: frozenset[int] | None) -> list[route.Finding]:
    """A RUN that calls install.sh uses the build cache and links its venvs' files."""
    findings = []
    for first, last, text in dockerfile_instructions()[0]:
        installs = text.count("requirements/install.sh")
        if not text.startswith("RUN ") or not installs:
            continue
        if added is not None and not added & set(range(first, last + 1)):
            continue
        if BUILD_CACHE_MOUNT not in text or BUILD_CACHE_ENV not in text:
            findings.append(
                route.Finding(
                    "major",
                    DOCKERFILE,
                    first,
                    "install/docker-cache",
                    f"RUN calls install.sh without the build cache; add {BUILD_CACHE_MOUNT} "
                    f"and run `{BUILD_CACHE_ENV}` first, so downloads persist between builds",
                )
            )
        if installs > 1 and text.count("dedup_venvs") < installs:
            findings.append(
                route.Finding(
                    "major",
                    DOCKERFILE,
                    first,
                    "install/docker-cache",
                    f"RUN installs {installs} venvs; follow each install.sh with dedup_venvs, "
                    "or every venv keeps its own copy of the packages they share",
                )
            )
        if text.count("--no-root") < installs:
            findings.append(
                route.Finding(
                    "minor",
                    DOCKERFILE,
                    first,
                    "install/docker-cache",
                    "install.sh without --no-root installs sys_deps.sh again, which the "
                    "image already ran in its own layer",
                )
            )
    return findings


def main() -> int:
    args = route.check_parser(__doc__.splitlines()[0]).parse_args()
    selection = route.select("install", args)
    findings: list[route.Finding] = []
    for change in selection.changes:
        if change.status == "D":
            continue
        if change.path.startswith(
            ("requirements/", "tests/e2e_tests/", ".github/scripts/")
        ) and change.path.endswith(".sh"):
            findings += check_syntax(change.path)
        if change.path == INSTALL:
            current = (route.REPO_ROOT / INSTALL).read_text(encoding="utf-8")
            findings += selection.relevant(check_install_lines(current.splitlines()))
            findings += selection.relevant(check_pinned_checkouts(current.splitlines()))
            findings += check_docker_stages(selection, current)
        if change.path == DOCKERFILE:
            findings += check_docker_layers(selection.lines(change))
            findings += check_docker_cache(selection.lines(change))
        if change.path.startswith("tests/e2e_tests/") and change.path.endswith(".yaml"):
            if change.status == "A" or selection.all_lines:
                findings += check_ci_tests.check_e2e_wiring(change, route.REPO_ROOT)
            cfg_lines = (
                (route.REPO_ROOT / change.path).read_text(encoding="utf-8").splitlines()
            )
            findings += selection.relevant(
                check_ci_tests.check_e2e_config(change.path, cfg_lines)
            )
        if check_ci_tests.is_test_workflow(change.path):
            wf_lines = (
                (route.REPO_ROOT / change.path).read_text(encoding="utf-8").splitlines()
            )
            findings += selection.relevant(
                check_ci_tests.check_workflow(change.path, wf_lines, route.REPO_ROOT)
            )
    return route.report("install", findings)


if __name__ == "__main__":
    raise SystemExit(main())
