#!/usr/bin/env python3
"""Offline, fail-closed verifier for the C2R7 Paddle-MUSA source closure."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile


ARTIFACT_SIZE = 6_318_080
ARTIFACT_SHA256 = "8bc8acf86a1703655fc3e247dc83a9b77919d324ec740b11592d129d73b8b961"
COMMIT = "607ef3c045a88d0cda868771c91e862c052be0da"
TREE = "45ba2f79fc19c38fb7c439cec7c4afc6712e6215"
LICENSE_SHA256 = "ff6311c56c1b22c9209c96cc8afc16da91c24ee55a15e14ebc46fe1960dbd856"
PREFIX = "paddle_musa"
GITLINKS = {
    "Paddle": "529fbc7139f44da6c0046c5aa99959d1aa43c9d4",
    "backends/musa/third_party/mutlass": "cf3c404a401ef279f36260f3473650312073c3f1",
}
REPO = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO / "Docs/Notes/evidence/paddle-musa-607ef3c0.manifest.tsv"


class ClosureError(RuntimeError):
    pass


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_object(kind: str, payload: bytes) -> str:
    framed = kind.encode() + b" " + str(len(payload)).encode() + b"\0" + payload
    return hashlib.sha1(framed).hexdigest()


def safe_relative(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise ClosureError(f"unsafe archive path: {name!r}")
    if path.parts[0] != PREFIX:
        raise ClosureError(f"archive member outside {PREFIX}/: {name!r}")
    relative = PurePosixPath(*path.parts[1:]).as_posix()
    return "" if relative == "." else relative


def safe_link(relative: str, target: str) -> None:
    link = PurePosixPath(target)
    if link.is_absolute():
        raise ClosureError(f"absolute symlink target at {relative}: {target!r}")
    stack = list(PurePosixPath(relative).parent.parts)
    for part in link.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                raise ClosureError(f"escaping symlink at {relative}: {target!r}")
            stack.pop()
        else:
            stack.append(part)


def archive_entries(artifact: Path) -> tuple[list[tuple[str, str, str, str]], str]:
    if artifact.stat().st_size != ARTIFACT_SIZE:
        raise ClosureError(f"artifact size mismatch: {artifact.stat().st_size} != {ARTIFACT_SIZE}")
    actual_sha = digest(artifact)
    if actual_sha != ARTIFACT_SHA256:
        raise ClosureError(f"artifact SHA-256 mismatch: {actual_sha}")
    rows = []
    seen = set()
    with tarfile.open(artifact, "r:") as archive:
        commit = archive.pax_headers.get("comment", "")
        if commit != COMMIT:
            raise ClosureError(f"archive commit mismatch: {commit!r}")
        for member in archive:
            relative = safe_relative(member.name.rstrip("/"))
            if relative in seen:
                raise ClosureError(f"duplicate archive path: {relative!r}")
            seen.add(relative)
            mode = f"{member.mode & 0o7777:04o}"
            if member.isdir():
                kind, identity = "dir", "-"
            elif member.isfile():
                stream = archive.extractfile(member)
                if stream is None:
                    raise ClosureError(f"cannot read file: {relative}")
                data = stream.read()
                if len(data) != member.size:
                    raise ClosureError(f"short archive file: {relative}")
                kind, identity = "file", hashlib.sha256(data).hexdigest()
            elif member.issym():
                safe_link(relative, member.linkname)
                kind, identity = "symlink", member.linkname
            else:
                raise ClosureError(f"unsupported archive member at {relative}: {member.type!r}")
            if relative == ".git" or relative.endswith("/.git"):
                raise ClosureError(f"nested Git metadata rejected: {relative}")
            rows.append((relative, mode, kind, identity))
    if not rows or rows[0][:3] != ("", "0775", "dir"):
        raise ClosureError("archive does not have the exact expected root entry")
    return rows, commit


def render_manifest(rows: list[tuple[str, str, str, str]]) -> str:
    return "path\tmode\ttype\tsha256-or-symlink-target\n" + "".join(
        f"{path}\t{mode}\t{kind}\t{identity}\n" for path, mode, kind, identity in rows
    )


def load_manifest(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ClosureError(f"cannot read manifest {path}: {exc}") from exc


def verify_manifest(rows: list[tuple[str, str, str, str]], manifest: Path) -> None:
    expected = load_manifest(manifest)
    actual = render_manifest(rows)
    if actual != expected:
        raise ClosureError("complete archive path/mode/content manifest mismatch")


def extract(artifact: Path, destination: Path) -> Path:
    rows, _ = archive_entries(artifact)
    if destination.exists() or destination.is_symlink():
        raise ClosureError(f"extraction destination must be fresh: {destination}")
    destination.mkdir(mode=0o755, parents=False)
    root = destination / PREFIX
    with tarfile.open(artifact, "r:") as archive:
        for member, (relative, mode_text, kind, _) in zip(archive, rows, strict=True):
            target = root if not relative else root.joinpath(*PurePosixPath(relative).parts)
            if kind == "dir":
                target.mkdir(mode=int(mode_text, 8), exist_ok=False)
            elif kind == "file":
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ClosureError(f"cannot extract file: {relative}")
                with target.open("xb") as output:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        output.write(chunk)
            else:
                target.symlink_to(member.linkname)
            if kind != "symlink":
                target.chmod(int(mode_text, 8))
    return root


def filesystem_rows(root: Path) -> list[tuple[str, str, str, str]]:
    if root.is_symlink() or not root.is_dir():
        raise ClosureError(f"source root is not a real directory: {root}")
    rows = [("", f"{stat.S_IMODE(root.lstat().st_mode):04o}", "dir", "-")]
    paths = sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix().encode())
    for path in paths:
        relative = path.relative_to(root).as_posix()
        info = path.lstat()
        mode = f"{stat.S_IMODE(info.st_mode):04o}"
        if relative == ".git" or relative.endswith("/.git"):
            raise ClosureError(f"nested Git metadata rejected: {relative}")
        if stat.S_ISLNK(info.st_mode):
            target = os.readlink(path)
            safe_link(relative, target)
            rows.append((relative, mode, "symlink", target))
        elif stat.S_ISDIR(info.st_mode):
            rows.append((relative, mode, "dir", "-"))
        elif stat.S_ISREG(info.st_mode):
            rows.append((relative, mode, "file", digest(path)))
        else:
            raise ClosureError(f"unsupported filesystem node: {relative}")
    return rows


def git_tree(root: Path) -> str:
    leaves: dict[str, tuple[str, str]] = {}
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix().encode()):
        relative = path.relative_to(root).as_posix()
        if relative in GITLINKS:
            if not path.is_dir() or path.is_symlink() or any(path.iterdir()):
                raise ClosureError(f"gitlink is not an empty real directory: {relative}")
            leaves[relative] = ("160000", GITLINKS[relative])
            continue
        if any(relative.startswith(link + "/") for link in GITLINKS):
            continue
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            data = path.read_bytes()
            leaves[relative] = ("100755" if info.st_mode & 0o111 else "100644", git_object("blob", data))
        elif stat.S_ISLNK(info.st_mode):
            leaves[relative] = ("120000", git_object("blob", os.readlink(path).encode()))

    def build(prefix: str = "") -> str:
        direct: dict[str, tuple[str, str]] = {}
        directories = set()
        for path, value in leaves.items():
            if prefix and not path.startswith(prefix + "/"):
                continue
            tail = path[len(prefix) + 1 :] if prefix else path
            head, separator, _ = tail.partition("/")
            if separator:
                directories.add(head)
            else:
                direct[head] = value
        for directory in directories:
            child = f"{prefix}/{directory}" if prefix else directory
            direct[directory] = ("40000", build(child))
        payload = b""
        for name in sorted(direct, key=lambda item: item.encode()):
            mode, identity = direct[name]
            payload += mode.encode() + b" " + name.encode() + b"\0" + bytes.fromhex(identity)
        return git_object("tree", payload)

    return build()


def verify_source(root: Path, manifest: Path) -> None:
    rows = filesystem_rows(root)
    verify_manifest(rows, manifest)
    tree = git_tree(root)
    if tree != TREE:
        raise ClosureError(f"Git tree mismatch: {tree} != {TREE}")
    license_sha = digest(root / "LICENSE")
    if license_sha != LICENSE_SHA256:
        raise ClosureError(f"license SHA-256 mismatch: {license_sha}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--extract-to", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--print-manifest", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.print_manifest:
            if args.artifact is None:
                raise ClosureError("--print-manifest requires --artifact")
            rows, _ = archive_entries(args.artifact)
            sys.stdout.write(render_manifest(rows))
            return 0
        if args.artifact is None and args.source is None:
            parser.error("at least one of --artifact or --source is required")
        if args.extract_to is not None and args.artifact is None:
            parser.error("--extract-to requires --artifact")
        root = args.source
        if args.artifact is not None:
            rows, commit = archive_entries(args.artifact)
            verify_manifest(rows, args.manifest)
            print(f"artifact: OK size={ARTIFACT_SIZE} sha256={ARTIFACT_SHA256} commit={commit}")
            if args.extract_to is not None:
                root = extract(args.artifact, args.extract_to)
                print(f"extraction: OK retained={root}")
        if root is not None:
            verify_source(root, args.manifest)
            print(f"source: OK tree={TREE} license_sha256={LICENSE_SHA256} paths={len(filesystem_rows(root))}")
        return 0
    except (ClosureError, OSError, tarfile.TarError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
