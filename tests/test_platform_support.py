"""PEP 508 marker coverage for the verified Python 3.12 wheel matrix."""

from __future__ import annotations

from pathlib import Path

from packaging.requirements import Requirement

REQUIREMENTS = Path(__file__).parents[1] / "requirements.txt"


def _torch_requirement(system: str, machine: str) -> Requirement | None:
    environment = {
        "implementation_name": "cpython",
        "implementation_version": "3.12.15",
        "os_name": "nt" if system == "win32" else "posix",
        "platform_machine": machine,
        "platform_python_implementation": "CPython",
        "platform_release": "",
        "platform_system": {"darwin": "Darwin", "win32": "Windows", "linux": "Linux"}[system],
        "platform_version": "",
        "python_full_version": "3.12.15",
        "python_version": "3.12",
        "sys_platform": system,
    }
    requirements = [
        Requirement(line.strip())
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("torch==")
    ]
    matches = [
        requirement
        for requirement in requirements
        if requirement.marker is not None and requirement.marker.evaluate(environment)
    ]
    assert len(matches) <= 1
    return matches[0] if matches else None


def test_torch_requirement_selects_verified_python_312_platform_wheels() -> None:
    assert str(_torch_requirement("linux", "x86_64").specifier) == "==2.9.1+cpu"
    assert str(_torch_requirement("linux", "aarch64").specifier) == "==2.9.1+cpu"
    assert str(_torch_requirement("win32", "AMD64").specifier) == "==2.9.1+cpu"
    assert str(_torch_requirement("darwin", "arm64").specifier) == "==2.9.1"


def test_unsupported_architectures_do_not_receive_a_mismatched_torch_pin() -> None:
    assert _torch_requirement("darwin", "x86_64") is None
    assert _torch_requirement("win32", "ARM64") is None
