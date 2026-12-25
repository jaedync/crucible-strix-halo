#!/usr/bin/env python3
"""Check the GET /v1/identity answer of a release server against the manifest of its archive.

Usage: python3 tools/release_identity.py IDENTITY.json MANIFEST.json

The smoke test of a release imports check(). The file needs only the standard library, so it can be copied next to the
smoke test on the test machine. Exit 1: the answer does not name the release.
"""
import json
import re
import sys
from pathlib import Path

COMMIT_RE = re.compile(r"^[0-9a-f]{40}\Z")


class IdentityError(ValueError):
    pass


def check(identity, version, commit):
    """Raise IdentityError unless the answer names this version and this full commit, with a digest of the weights."""
    if not isinstance(commit, str) or not COMMIT_RE.match(commit):
        raise IdentityError(f"commit is {commit!r}, not a 40-character lowercase hex SHA")
    weights = identity.get("weights") or {}
    expected = {"object": "crucible.identity", "schema_version": 1, "version": version, "commit": commit}
    for key, value in expected.items():
        if identity.get(key) != value:
            raise IdentityError(f"{key} is {identity.get(key)!r}, not {value!r}")
    if not weights.get("manifest_sha256"):
        raise IdentityError("weights.manifest_sha256 is empty")
    if "/home/" in json.dumps(identity):
        raise IdentityError("the answer holds a path of a home folder")


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    identity, manifest = (json.loads(Path(path).read_text()) for path in argv)
    try:
        check(identity, manifest["tag"].removeprefix("v"), manifest["commit"])
    except IdentityError as error:
        print(f"release_identity: {error}", file=sys.stderr)
        return 1
    print(f"identity OK: {manifest['tag']} {manifest['commit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
