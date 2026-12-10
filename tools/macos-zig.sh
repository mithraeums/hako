#!/bin/sh
# macos-zig.sh: the macOS release, one universal hakm (arm64, x86_64, x86_64h), built by
# zig on any system. GitHub's Mac runners could not be had for v0.0.13 (twice cancelled
# unstarted), so the release builds it on Linux. The oldest macOS is chosen on purpose:
# 11 on Apple silicon (its first), 10.15 on Intel (Apple's toolchain stamped the runner's
# own, 26 for v0.0.12). arm64 gets the M1's features (dotprod), as Apple's default gave
# it; x86_64h is Haswell, which macOS itself picks on a newer Intel Mac. zig's linker
# signs the arm64 slice ad hoc, which Apple silicon requires; tools/macfat.py joins the
# slices as lipo would. The sources are the Makefile's SRC.
#   sh tools/macos-zig.sh [OUT]   build it (default ./hakm)
#   sh tools/macos-zig.sh check   build it here and check it: three slices lipo reads, the
#                                 arm64 one signed, both Intel ones run, none asking for a
#                                 newer macOS than chosen (skipped without zig or off macOS)
# ZIG=path names zig.
set -eu
cd "$(dirname "$0")/.."
ZIG=${ZIG:-zig}
SRC=$(sed -n 's/^SRC := //p' Makefile)
[ -n "$SRC" ] || { echo "macos-zig: no SRC in the Makefile"; exit 1; }
FLAGS="-O3 -std=c11 -D_DEFAULT_SOURCE -Wall -Wextra -ffast-math -pthread -Wno-date-time"
B=build

build() {
	mkdir -p $B
	# shellcheck disable=SC2086
	"$ZIG" cc -target aarch64-macos.11.0 -mcpu=apple_m1 $FLAGS -o $B/hakm-mac-arm64 cli/main.c $SRC -lm -lpthread
	# shellcheck disable=SC2086
	"$ZIG" cc -target x86_64-macos.10.15 -mcpu=x86_64 $FLAGS -o $B/hakm-mac-x86_64 cli/main.c $SRC -lm -lpthread
	# shellcheck disable=SC2086
	"$ZIG" cc -target x86_64-macos.10.15 -mcpu=haswell $FLAGS -o $B/hakm-mac-x86_64h cli/main.c $SRC -lm -lpthread
	python3 tools/macfat.py "$1" arm64=$B/hakm-mac-arm64 x86_64=$B/hakm-mac-x86_64 x86_64h=$B/hakm-mac-x86_64h
}

case "${1:-hakm}" in
check)
	if ! command -v "$ZIG" >/dev/null 2>&1 || [ "$(uname -s)" != Darwin ]; then echo "macos-check: needs zig on a Mac, skipped"; exit 0; fi
	out=$B/hakm-mac
	build $out >/dev/null
	[ "$(lipo -archs $out)" = "arm64 x86_64 x86_64h" ] || { echo "macos-check: slices are '$(lipo -archs $out)'"; exit 1; }
	codesign -v --arch arm64 $out || { echo "macos-check: the arm64 slice is not signed"; exit 1; }
	for a in x86_64 x86_64h; do
		lipo $out -thin $a -output $B/hakm-mac-run
		$B/hakm-mac-run --version | grep -q "^hakm v" || { echo "macos-check: the $a slice does not run here"; exit 1; }
	done
	for a in arm64:11.0 x86_64:10.15 x86_64h:10.15; do
		m=$(otool -arch "${a%%:*}" -l $out | awk '/minos/ {print $2; exit}')
		[ "$m" = "${a#*:}" ] || { echo "macos-check: ${a%%:*} asks for macOS $m"; exit 1; }
	done
	echo "macos-check: universal hakm by zig: arm64 (signed, macOS 11), x86_64 and x86_64h (run here, macOS 10.15)" ;;
*) build "$1" ;;
esac
