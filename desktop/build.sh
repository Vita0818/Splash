#!/bin/sh
set -eu
SOURCE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
DEST=${1:?Pass an output directory that does not yet contain Ternion Desk.app}
mkdir -p "$DEST"
DEST=$(CDPATH= cd -- "$DEST" && pwd -P)
APP="$DEST/Ternion Desk.app"
mkdir "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$SOURCE/Info.plist" "$APP/Contents/Info.plist"
cp "$SOURCE/launcher" "$APP/Contents/MacOS/TernionDesk"
chmod 755 "$APP/Contents/MacOS/TernionDesk"
for name in catalog.py gateway.py desk.html TernionDesk.icns TernionDesk.svg; do
    cp "$SOURCE/$name" "$APP/Contents/Resources/"
done
DESK_SWIFT_CACHE=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/ternion-desk-swift.XXXXXXXX")
trap '/bin/rm -rf "$DESK_SWIFT_CACHE"' EXIT
/usr/bin/xcrun --sdk macosx swiftc -parse-as-library -O -target arm64-apple-macosx26.4 \
    -module-cache-path "$DESK_SWIFT_CACHE" -o "$APP/Contents/MacOS/TernionDeskWindow" "$SOURCE/window.swift"
cp "$SOURCE/试用说明.md" "$DEST/"
printf '%s\n' "$APP"
