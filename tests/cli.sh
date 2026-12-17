#!/usr/bin/env bash
# The command line's handling of names, failures and the last answer's time, on tones ffmpeg makes in a temporary
# folder. Run from the repository after building:
#
#   tests/cli.sh build/astx_ks
set -u

program=$(cd "$(dirname "${1:?usage: tests/cli.sh build/astx_ks}")" && pwd)/$(basename "$1")
work=$(mktemp -d)
trap 'chmod -R u+w "$work"; rm -rf "$work"' EXIT
failed=0

tone () { ffmpeg -nostdin -v error -y -f lavfi -i "sine=frequency=220:duration=$2" -ar 44100 "$work/$1"; }

expect () { if [ "$2" = "$3" ]; then echo "ok: $1"; else echo "FAILED: $1 (got '$2', wanted '$3')"; failed=1; fi; }

mkdir -p "$work/a" "$work/b" "$work/locked"
tone a/take.wav 2
tone b/take.wav 3
tone short.wav 4.2
tone ten.wav 10
tone long.wav 9.3

"$program" --key-features "$work/same" "$work/a/take.wav" "$work/b/take.wav" > /dev/null 2>&1
expect "two inputs with one name are refused" "$? $(ls "$work/same" 2> /dev/null | wc -l | tr -d ' ')" "1 0"

"$program" --key "$work/missing.wav" > /dev/null 2>&1
expect "a missing file fails --key" $? 1

"$program" --key-features "$work/out" "$work/missing.wav" "$work/short.wav" > /dev/null 2>&1
expect "a missing file fails --key-features, the others still written" "$? $(ls "$work/out" 2> /dev/null)" "1 short.f32"

chmod a-w "$work/locked"
"$program" --key-features "$work/locked" "$work/short.wav" > /dev/null 2>&1
expect "a folder that cannot be written to fails" $? 1

last () { "$program" --key "$work/$1" | tail -1 | cut -d: -f1 | tr -d ' '; }

expect "4.2 s ends at 4.2 s" "$(last short.wav)" 4.2s
expect "10 s ends at 10 s" "$(last ten.wav)" 10s
expect "9.3 s ends at 9.3 s" "$(last long.wav)" 9.3s

exit $failed
