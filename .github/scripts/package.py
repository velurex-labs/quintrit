#!/usr/bin/env python3
"""Packs the programs and the C library of one platform into release archives.

Usage (from the repository root, after `cargo build --release -p quintrit-runtime --bin quintrit`,
`cargo build --release -p quintrit-server` and `cargo build --profile release-unwind -p quintrit-c`):

    python .github/scripts/package.py --platform linux-x86_64 --out dist [--licenses LICENSES.md [--tool-licenses LICENSES.md]]

It writes `quintrit-<platform>.<ext>` (the programs `quintrit` and `quintrit-server`; `--tool-licenses` names their
license list where it differs from that of the library) and `quintrit-c-<platform>.<ext>` (headers, shared and
static library, a `README.txt` with the compile and link commands, the files for CMake and pkg-config, and the C and
C++ examples). `--c-library-only` writes the second one alone; it needs only the library to be built. `.zip` is used for
Windows platforms, `.tar.gz` for the others. The names carry no version on purpose,
so that `https://github.com/<owner>/<repo>/releases/latest/download/quintrit-linux-x86_64.tar.gz` always names the newest
release; the version is written into the `VERSION` file inside each archive. Only the Python standard library is used.
"""

import argparse
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "rust" / "target"


def workspace_version() -> str:
    text = (ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8")
    section = text.split("[workspace.package]", 1)[1]
    match = re.search(r'^version\s*=\s*"([^"]+)"', section, re.MULTILINE)
    if not match:
        sys.exit("cannot read the version from rust/Cargo.toml")
    return match.group(1)


def render(template: Path, out: Path, values: dict) -> Path:
    """Writes `template` with every `@NAME@` replaced to `out` (with LF line ends) and returns `out`."""
    text = template.read_text(encoding="utf-8")
    for name, value in values.items():
        text = text.replace(f"@{name}@", value)
    left = re.search(r"@[A-Z]+@", text)
    if left:
        sys.exit(f"{template}: no value for {left.group(0)}")
    out.write_bytes(text.encode("utf-8"))
    return out


def c_usage_files(platform: str, version: str, work: Path) -> dict:
    """The files of the C library archive beside the headers and libraries: usage, build system files and examples."""
    windows = platform.startswith("windows")
    packaging = ROOT / "rust" / "crates" / "quintrit-c" / "packaging"
    examples = ROOT / "examples"
    major, minor = version.split(".")[:2]
    requirements = "macOS" if platform.startswith("macos") else "glibc 2.35 or newer (Ubuntu 22.04, Debian 12 or newer)"
    values = {"VERSION": version, "MAJOR": major, "MINOR": minor, "PLATFORM": platform, "REQUIREMENTS": requirements}

    readme = "README-windows.txt.in" if windows else "README-unix.txt.in"
    files = {
        "README.txt": render(packaging / readme, work / "_C_README.txt", values),
        "lib/cmake/quintrit/quintrit-config.cmake": packaging / "quintrit-config.cmake",
        "lib/cmake/quintrit/quintrit-config-version.cmake": render(
            packaging / "quintrit-config-version.cmake.in", work / "_config-version.cmake", values
        ),
        "examples/CMakeLists.txt": examples / "CMakeLists.txt",
    }
    if not windows:
        files["lib/pkgconfig/quintrit.pc"] = render(packaging / "quintrit.pc.in", work / "_quintrit.pc", values)
        files["examples/Makefile"] = examples / "Makefile"
    for language, suffix in (("c", "c"), ("cpp", "cpp")):
        sources = sorted((examples / language).glob(f"*.{suffix}"))
        if not sources:
            sys.exit(f"no examples in {examples / language}")
        for source in sources:
            files[f"examples/{language}/{source.name}"] = source
    return files


def write_archive(out: Path, top: str, files: dict, windows: bool) -> Path:
    """Writes `files` (archive path -> source path) below the directory `top` and returns the archive path."""
    if windows:
        archive = out / f"{top}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name, src in sorted(files.items()):
                z.write(src, f"{top}/{name}")
    else:
        archive = out / f"{top}.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            for name, src in sorted(files.items()):
                info = t.gettarinfo(str(src), f"{top}/{name}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with open(src, "rb") as f:
                    t.addfile(info, f)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", required=True, help="platform name used in the archive names, e.g. linux-x86_64")
    parser.add_argument("--out", required=True, type=Path, help="directory that receives the archives")
    parser.add_argument("--licenses", type=Path, help="third-party license list to include")
    parser.add_argument("--tool-licenses", type=Path, help="third-party license list of the programs (default: --licenses)")
    parser.add_argument("--version", help="version to write into the archives (default: the workspace version)")
    parser.add_argument("--c-library-only", action="store_true", help="write only the archive of the C library")
    args = parser.parse_args()

    windows = args.platform.startswith("windows")
    version = args.version or workspace_version()
    args.out.mkdir(parents=True, exist_ok=True)

    version_file = args.out / "_VERSION"
    version_file.write_bytes((version + "\n").encode("utf-8"))  # a LF line end on every platform
    common = {"LICENSE": ROOT / "LICENSE", "NOTICE": ROOT / "NOTICE", "VERSION": version_file}
    if args.licenses:
        common["THIRD_PARTY_LICENSES.md"] = args.licenses

    # The programs: the command-line tool and the HTTP server.
    cli_archive = None
    if not args.c_library_only:
        suffix = ".exe" if windows else ""
        exe, server = f"quintrit{suffix}", f"quintrit-server{suffix}"
        for program in (exe, server):
            if not (TARGET / "release" / program).is_file():
                sys.exit(f"missing {TARGET / 'release' / program}")
        readme = args.out / "_README.txt"
        readme.write_text(
            "Quintrit command-line tool and HTTP server\n\n"
            "Run `quintrit --help`, or generate text with a GGUF model that has ternary weights:\n\n"
            f"    {exe} --model path/to/model.gguf --prompt \"What is ternary computing?\" --chat-template --temp 0.0\n\n"
            "Serve a model with a subset of the OpenAI API at http://127.0.0.1:8080, reachable from this machine only\n"
            f"(`{server} --help` lists the options):\n\n"
            f"    {server} --model path/to/model.gguf\n\n"
            "No installation and no Rust toolchain are needed; the instruction set (AVX2, AVX-512, NEON) is chosen when the\n"
            "program starts. Documentation: https://github.com/velurex-labs/quintrit\n",
            encoding="utf-8",
        )
        files = dict(common)
        if args.tool_licenses:
            files["THIRD_PARTY_LICENSES.md"] = args.tool_licenses
        for program in (exe, server):
            files[program] = TARGET / "release" / program
        files["README.txt"] = readme
        cli_archive = write_archive(args.out, f"quintrit-{args.platform}", files, windows)
        readme.unlink()

    # C library: headers plus the shared and the static library of the profile `release-unwind` (panics unwind, so a
    # defect in the library becomes an error code instead of ending the host process).
    libdir = TARGET / "release-unwind"
    include = ROOT / "rust" / "crates" / "quintrit-c" / "include"
    if windows:
        libs = ["quintrit_c.dll", "quintrit_c.dll.lib", "quintrit_c.lib"]
    elif args.platform.startswith("macos"):
        libs = ["libquintrit_c.dylib", "libquintrit_c.a"]
    else:
        libs = ["libquintrit_c.so", "libquintrit_c.a"]
    files = dict(common)
    for header in ("quintrit.h", "quintrit.hpp"):
        files[f"include/{header}"] = include / header
    for lib in libs:
        if not (libdir / lib).is_file():
            sys.exit(f"missing {libdir / lib}")
        files[f"lib/{lib}"] = libdir / lib
    usage = c_usage_files(args.platform, version, args.out)
    files.update(usage)
    c_archive = write_archive(args.out, f"quintrit-c-{args.platform}", files, windows)

    for source in usage.values():
        if source.parent == args.out:
            source.unlink()
    version_file.unlink()
    if cli_archive:
        print(cli_archive)
    print(c_archive)


if __name__ == "__main__":
    main()
