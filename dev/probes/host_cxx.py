"""Select the C++ compiler and SDK flags for host-only probes."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def compiler_command():
    command = shlex.split(os.environ.get("CXX", ""))
    if command:
        if not shutil.which(command[0]):
            raise ValueError(f"CXX compiler command {command[0]!r} was not found")
        return command
    detected = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not detected:
        raise ValueError("no C++ compiler found on PATH; set CXX to a compiler command")
    return [detected]


def compiler_flags(compiler):
    if sys.platform != "darwin":
        return []
    sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip())
    flags = ["-isysroot", str(sdk)]
    libcxx = sdk / "usr/include/c++/v1"
    version = subprocess.check_output([*compiler, "--version"], text=True)
    if "clang" in version.lower() and (libcxx / "array").is_file():
        flags += ["-isystem", str(libcxx)]
    return flags
