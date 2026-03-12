"""Platform detection and configuration for cross-platform OpenFOAM support.

Detects the operating system, architecture, OpenFOAM installation method,
and available acceleration capabilities (GPU on Linux, Accelerate on macOS).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class Platform(str, Enum):
    LINUX = "linux"
    MACOS = "macos"
    WSL = "wsl"


class Architecture(str, Enum):
    X86_64 = "x86_64"
    ARM64 = "arm64"


class OpenFOAMInstallMethod(str, Enum):
    SYSTEM_PACKAGE = "system_package"       # apt/yum installed
    HOMEBREW_APP = "homebrew_app"           # macOS gerlero/openfoam-app
    SOURCE_COMPILED = "source_compiled"     # ~/OpenFOAM/OpenFOAM-*
    DOCKER = "docker"                       # Running inside Docker
    MULTIPASS = "multipass"                 # macOS Multipass VM
    NOT_FOUND = "not_found"


@dataclass
class PlatformInfo:
    """Detected platform information."""

    platform: Platform
    architecture: Architecture
    is_apple_silicon: bool
    chip_name: Optional[str]  # e.g. "Apple M2 Ultra"
    cpu_cores: int
    memory_gb: Optional[float]
    openfoam_install: OpenFOAMInstallMethod
    openfoam_version: Optional[str]
    openfoam_env_cmd: str  # Shell command to activate OpenFOAM environment
    shell: str  # "bash" or "zsh"
    has_accelerate: bool  # Apple Accelerate framework
    has_mpi: bool
    lib_suffix: str  # ".so" on Linux, ".dylib" on macOS


def detect_platform() -> PlatformInfo:
    """Detect the current platform and its capabilities."""
    sys_platform = _detect_os()
    arch = _detect_architecture()
    is_apple = sys_platform == Platform.MACOS and arch == Architecture.ARM64
    chip = _detect_chip_name() if is_apple else None
    cores = os.cpu_count() or 1
    mem = _detect_memory_gb()

    install_method, of_version, env_cmd = _detect_openfoam()
    shell = _detect_shell()
    has_accel = sys_platform == Platform.MACOS  # Always available on macOS
    has_mpi = shutil.which("mpirun") is not None

    lib_suffix = ".dylib" if sys_platform == Platform.MACOS else ".so"

    return PlatformInfo(
        platform=sys_platform,
        architecture=arch,
        is_apple_silicon=is_apple,
        chip_name=chip,
        cpu_cores=cores,
        memory_gb=mem,
        openfoam_install=install_method,
        openfoam_version=of_version,
        openfoam_env_cmd=env_cmd,
        shell=shell,
        has_accelerate=has_accel,
        has_mpi=has_mpi,
        lib_suffix=lib_suffix,
    )


# Cache the result so we only detect once per process
_cached_info: Optional[PlatformInfo] = None


def get_platform_info() -> PlatformInfo:
    """Get cached platform info (detects on first call)."""
    global _cached_info
    if _cached_info is None:
        _cached_info = detect_platform()
    return _cached_info


def is_macos() -> bool:
    return _detect_os() == Platform.MACOS


def is_apple_silicon() -> bool:
    return is_macos() and _detect_architecture() == Architecture.ARM64


# ── Internal detection helpers ─────────────────────────────────────────


def _detect_os() -> Platform:
    import sys
    if sys.platform == "darwin":
        return Platform.MACOS
    if sys.platform.startswith("linux"):
        # Check for WSL
        try:
            with open("/proc/version", "r") as f:
                if "microsoft" in f.read().lower():
                    return Platform.WSL
        except (FileNotFoundError, PermissionError):
            pass
        return Platform.LINUX
    return Platform.LINUX  # Default


def _detect_architecture() -> Architecture:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return Architecture.ARM64
    return Architecture.X86_64


def _detect_chip_name() -> Optional[str]:
    """Detect Apple Silicon chip name (e.g. 'Apple M2 Ultra')."""
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def _detect_memory_gb() -> Optional[float]:
    """Detect system memory in GB."""
    try:
        if _detect_os() == Platform.MACOS:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return int(result.stdout.strip()) / (1024**3)
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb / (1024**2)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def _detect_shell() -> str:
    """Detect the appropriate shell for running commands."""
    if _detect_os() == Platform.MACOS:
        # macOS default is zsh since Catalina, but bash works too
        if shutil.which("zsh"):
            return "zsh"
    return "bash"


def _detect_openfoam() -> tuple[OpenFOAMInstallMethod, Optional[str], str]:
    """Detect OpenFOAM installation and return (method, version, env_command).

    Returns the shell command needed to activate the OpenFOAM environment.
    """
    sys_platform = _detect_os()

    # ── macOS: Check Homebrew openfoam-app first ──
    if sys_platform == Platform.MACOS:
        # The gerlero/openfoam-app installs an 'openfoam' command
        of_cmd = shutil.which("openfoam")
        if of_cmd:
            version = _get_homebrew_openfoam_version()
            # The openfoam command sets up the environment when run with args
            # For sourcing, we use: eval "$(openfoam --env)"
            return OpenFOAMInstallMethod.HOMEBREW_APP, version, 'eval "$(openfoam --env)"'

        # Check Homebrew cellar paths
        homebrew_prefix = _get_homebrew_prefix()
        if homebrew_prefix:
            of_cellar = Path(homebrew_prefix) / "opt"
            for name in sorted(of_cellar.glob("openfoam*"), reverse=True):
                bashrc = name / "etc" / "bashrc"
                if bashrc.exists():
                    return (
                        OpenFOAMInstallMethod.HOMEBREW_APP,
                        name.name.replace("openfoam@", "").replace("openfoam", ""),
                        f"source {bashrc}",
                    )

    # ── Linux/WSL: Check system package installations ──
    linux_candidates = [
        ("/opt/openfoam12/etc/bashrc", "12"),
        ("/opt/openfoam11/etc/bashrc", "11"),
        ("/opt/openfoam10/etc/bashrc", "10"),
        ("/opt/openfoam/etc/bashrc", None),
        ("/usr/lib/openfoam/openfoam/etc/bashrc", None),
    ]
    for path, version in linux_candidates:
        if Path(path).exists():
            return OpenFOAMInstallMethod.SYSTEM_PACKAGE, version, f"source {path}"

    # ── Check user-compiled (both platforms) ──
    home = Path.home()
    for of_dir in sorted(home.glob("OpenFOAM/OpenFOAM-*"), reverse=True):
        bashrc = of_dir / "etc" / "bashrc"
        if bashrc.exists():
            version = of_dir.name.replace("OpenFOAM-", "")
            return OpenFOAMInstallMethod.SOURCE_COMPILED, version, f"source {bashrc}"

    # ── Check if already in PATH ──
    if shutil.which("simpleFoam") or shutil.which("blockMesh"):
        return OpenFOAMInstallMethod.SYSTEM_PACKAGE, None, ""

    # ── Check if running inside Docker ──
    if Path("/.dockerenv").exists():
        return OpenFOAMInstallMethod.DOCKER, None, "source /opt/openfoam12/etc/bashrc"

    return OpenFOAMInstallMethod.NOT_FOUND, None, ""


def _get_homebrew_prefix() -> Optional[str]:
    """Get the Homebrew installation prefix."""
    try:
        result = subprocess.run(
            ["brew", "--prefix"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    # Common defaults
    if Path("/opt/homebrew").exists():
        return "/opt/homebrew"
    if Path("/usr/local/Cellar").exists():
        return "/usr/local"
    return None


def _get_homebrew_openfoam_version() -> Optional[str]:
    """Get the installed OpenFOAM version from Homebrew."""
    try:
        result = subprocess.run(
            ["brew", "list", "--versions"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "openfoam" in line.lower():
                    parts = line.split()
                    if len(parts) >= 2:
                        return parts[-1]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def get_openfoam_library_paths() -> list[Path]:
    """Return platform-appropriate paths to search for OpenFOAM libraries."""
    info = get_platform_info()
    paths = [Path.home() / "OpenFOAM" / "platforms"]

    if info.platform == Platform.MACOS:
        homebrew_prefix = _get_homebrew_prefix()
        if homebrew_prefix:
            paths.append(Path(homebrew_prefix) / "lib")
            # Scan openfoam cellar entries
            cellar = Path(homebrew_prefix) / "Cellar"
            if cellar.exists():
                for of_dir in cellar.glob("openfoam*"):
                    paths.append(of_dir)
            opt = Path(homebrew_prefix) / "opt"
            for of_dir in opt.glob("openfoam*"):
                lib = of_dir / "lib"
                if lib.exists():
                    paths.append(lib)
    else:
        paths.extend([
            Path("/usr/lib/openfoam"),
            Path("/opt/openfoam12/lib"),
            Path("/opt/openfoam/lib"),
        ])

    return [p for p in paths if p.exists()]


def get_recommended_processors() -> int:
    """Return recommended number of processors for parallel OpenFOAM runs.

    On Apple Silicon, uses only performance cores (not efficiency cores).
    On Linux, uses all available cores minus 1.
    """
    cores = os.cpu_count() or 1

    if is_apple_silicon():
        # M2 Ultra: 16P+8E=24 total, use P-cores only
        # M2 Max: 8P+4E=12, M2 Pro: 8P+4E=12, M2: 4P+4E=8
        # Heuristic: use ~2/3 of cores (roughly the P-core count)
        return max(1, int(cores * 2 / 3))

    return max(1, cores - 1)


def get_install_instructions() -> str:
    """Return platform-specific OpenFOAM installation instructions."""
    info = get_platform_info()
    if info.openfoam_install != OpenFOAMInstallMethod.NOT_FOUND:
        return f"OpenFOAM is installed ({info.openfoam_install.value})"

    if info.platform == Platform.MACOS:
        return (
            "OpenFOAM not found. Install via Homebrew:\n"
            "  brew install --no-quarantine gerlero/openfoam/openfoam\n"
            "\n"
            "Or for a specific version:\n"
            "  brew install --no-quarantine gerlero/openfoam/openfoam@2506"
        )
    elif info.platform == Platform.WSL:
        return (
            "OpenFOAM not found. Install in WSL:\n"
            "  sudo add-apt-repository http://dl.openfoam.org/ubuntu\n"
            "  sudo apt update && sudo apt install openfoam12"
        )
    else:
        return (
            "OpenFOAM not found. Install on Ubuntu/Debian:\n"
            "  sudo add-apt-repository http://dl.openfoam.org/ubuntu\n"
            "  sudo apt update && sudo apt install openfoam12"
        )
