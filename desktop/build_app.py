#!/usr/bin/env python3
"""Assemble a separate, locally signed Splash app from verified inputs."""

from __future__ import annotations

import argparse
import hashlib
import os
import plistlib
import shutil
import subprocess
import stat
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_SHA256 = "4c0f032a5392a6c559f081a0052278fbc0ea5abee2d16b820a015cc9b1826a2d"
RUNTIME_FOLDER = "splash-1.4.0-arm64-macos26"
DEFAULT_PRODUCTS = ROOT / "build/swift-native/arm64-apple-macosx/debug"


def digest(path: Path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def copy_source(source: Path, target: Path):
    shutil.copytree(source, target, dirs_exist_ok=True, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))


def remove_signing_detritus(app: Path):
    """Clear Finder metadata from our staged copy, preserving security attributes."""
    # SwiftPM resources can be read-only. Only the freshly staged copy is made
    # owner-writable so Finder metadata can be removed before signing.
    for directory, names, files in os.walk(app, followlinks=False):
        for item in [Path(directory), *(Path(directory) / name for name in names + files)]:
            if not item.is_symlink():
                os.chmod(item, item.stat().st_mode | stat.S_IWUSR)
    for attribute in ("com.apple.FinderInfo", "com.apple.ResourceFork"):
        subprocess.run(["/usr/bin/xattr", "-dr", attribute, str(app)], check=True)


def build(archive: Path, products: Path, output: Path, icon: Path | None):
    if not archive.is_file() or digest(archive) != RUNTIME_SHA256:
        raise ValueError("The Splash 1.4.0 runtime archive is missing or its SHA-256 does not match.")
    required = [products / "Splash", products / "Sparkle.framework", products / "Splash_Splash.bundle",
                products / "SwiftTerm_SwiftTerm.bundle", ROOT / "build/splash", ROOT / "build/splash.metallib",
                ROOT / "build/host-step.metallib", ROOT / "app/THIRD_PARTY_NOTICES"]
    for item in required:
        if not item.exists():
            raise ValueError(f"Build input missing: {item}")
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing app: {output}")
    with tempfile.TemporaryDirectory(prefix=".splash24gb-", dir=output.parent) as tmp:
        stage = Path(tmp)
        # This exact archive is pinned and verified above; it contains no model weights.
        subprocess.run(["/usr/bin/tar", "-xzf", str(archive), "-C", str(stage)], check=True)
        runtime = stage / RUNTIME_FOLDER
        if not (runtime / "release.json").is_file():
            raise ValueError("The verified archive did not contain the expected runtime.")
        app = stage / "Splash.app"
        contents = app / "Contents"
        macos, resources, frameworks = (contents / name for name in ("MacOS", "Resources", "Frameworks"))
        for directory in (macos, resources, frameworks):
            directory.mkdir(parents=True)
        shutil.copy2(products / "Splash", macos / "Splash")
        shutil.copytree(products / "Sparkle.framework", frameworks / "Sparkle.framework", symlinks=True)
        for name in ("Splash_Splash.bundle", "SwiftTerm_SwiftTerm.bundle"):
            shutil.copytree(products / name, resources / name, symlinks=True)
        shutil.move(runtime, resources / "splash")
        runtime = resources / "splash"
        copy_source(ROOT / "server", runtime / "server")
        copy_source(ROOT / "install", runtime / "install")
        copy_source(ROOT / "desktop", runtime / "desktop")
        for name in ("splash", "splash.metallib", "host-step.metallib"):
            shutil.copy2(ROOT / "build" / name, runtime / "engine" / name)
        shutil.copy2(ROOT / "desktop/markdown-links.js", runtime / "server/chat-assets/markdown-links.js")
        shutil.copy2(ROOT / "LICENSE", resources / "LICENSE")
        shutil.copy2(ROOT / "app/THIRD_PARTY_NOTICES", resources / "DESKTOP_THIRD_PARTY_NOTICES")
        info = {
            "CFBundleDisplayName": "Splash", "CFBundleExecutable": "Splash",
            "CFBundleIdentifier": "cn.vita.splash24gb", "CFBundleName": "Splash",
            "CFBundlePackageType": "APPL", "CFBundleShortVersionString": "1.4.0",
            "CFBundleVersion": "1", "LSMinimumSystemVersion": "26.4",
            "LSApplicationCategoryType": "public.app-category.developer-tools",
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
            "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "Splash community adaptation; see included licenses.",
        }
        if icon and icon.is_file():
            shutil.copy2(icon, resources / "AppIcon.icns")
            info["CFBundleIconFile"] = "AppIcon"
        with (contents / "Info.plist").open("wb") as stream:
            plistlib.dump(info, stream)
        # Ad-hoc signing is local to this separately named app. No updater feed is installed.
        remove_signing_detritus(app)
        subprocess.run(["/usr/bin/codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)], check=True)
        app.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-archive", type=Path, required=True)
    parser.add_argument("--products", type=Path, default=DEFAULT_PRODUCTS)
    parser.add_argument("--output", type=Path, default=ROOT / "build/Splash.app")
    parser.add_argument("--icon", type=Path, default=Path("/Applications/Splash.app/Contents/Resources/AppIcon.icns"))
    args = parser.parse_args()
    try:
        print(build(args.runtime_archive, args.products, args.output, args.icon))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"App build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
