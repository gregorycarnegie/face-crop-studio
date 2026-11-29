#!/usr/bin/env bash
# Run fcs-qt's QML tests (tst_*.qml) against MockStudio, with Qt's qmltestrunner on PATH:
#   ./fcs-qt/tests/qml/run.sh [qmltestrunner options]
# Stage the tests beside the app's QML so both use the same mock Studio singleton.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../../src/fcs_qt"
modules="$(mktemp -d)"
trap 'rm -rf "$modules"' EXIT
module="$modules/fcs_qt"
mkdir "$module"
cp "$src"/*.qml "$here"/*.qml "$here"/*.js "$module/"
# The compiled resources and Rust Studio metadata only apply to the production module.
grep -Ev '^(prefer|typeinfo) ' "$src/qmldir" > "$module/qmldir"
echo 'singleton Studio 1.0 Studio.qml' >> "$module/qmldir"
# Basic, as main.rs pins it; a desktop style would draw (and warn) differently.
QT_QUICK_CONTROLS_STYLE=Basic QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" qmltestrunner -import "$modules" -input "$module" "$@"
