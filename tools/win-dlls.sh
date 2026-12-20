#!/bin/sh
# win-dlls.sh: fail if a Windows build of hakm imports a DLL stock Windows lacks.
# Taken from hako-code (12-10): its release hako.exe and hake.exe imported MinGW's
# libwinpthread-1.dll and never started on a clean Windows (0xC0000135) while CI passed,
# since the runner's PATH has Git for Windows' copy of that DLL. hakm.exe links static
# (the Makefile, for a CC that defines _WIN32), and this holds it there.
#   sh tools/win-dlls.sh EXE...   check these (release.yml, on both release exes)
#   sh tools/win-dlls.sh check    cross-build hakm.exe with MinGW from a copy of this tree,
#                                 as release.yml builds it, and check that (skipped without
#                                 MinGW; MINGW_CC= names another compiler)
# Needs objdump (binutils, or llvm's on macOS).
set -e
if [ "${1:-}" = check ]; then
	cc=${MINGW_CC:-x86_64-w64-mingw32-gcc}
	command -v "$cc" >/dev/null || { echo "win-dlls: no $cc, skipped"; exit 0; }
	t=$(mktemp -d)
	trap 'rm -rf "$t"' EXIT
	# the tree as a commit would take it, built outside the clone: no hakm.exe left in it
	git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf - | tar -xf - -C "$t"
	make -C "$t" hakm CC="$cc" ARCH=-march=x86-64-v2 >/dev/null
	set -- "$t/hakm.exe"
fi
[ $# -gt 0 ] || { echo "usage: win-dlls.sh EXE... | check"; exit 2; }
ok='^(kernel32|msvcrt|ucrtbase|ws2_32|advapi32|user32|shell32|ole32|bcrypt|crypt32|secur32|ntdll|api-ms-win-[a-z0-9-]+)\.dll$'
st=0
for exe in "$@"; do
	dlls=$(objdump -p "$exe" | sed -n 's/.*DLL Name: *//p' | tr 'A-Z' 'a-z')
	[ -n "$dlls" ] || { echo "win-dlls: $exe: no import table read (objdump?)"; st=1; continue; }
	bad=$(printf '%s\n' "$dlls" | grep -Ev "$ok" || true)
	if [ -n "$bad" ]; then
		echo "win-dlls: $exe imports what stock Windows lacks: $(echo $bad)"; st=1
	else
		echo "win-dlls: $(basename "$exe") ok ($(echo $dlls))"
	fi
done
exit $st
