#!/bin/sh
# Runs Eldprov on one part (====) of a guarantees.eldprov (written blind by the spec thread: never edit it), with the
# program root PART.olang beside this script; PART-memory uses PART's root. From oann's root: sh PATH/check.sh ELDPROV_BUILD PART
set -e
build=$1
part=$2
root=${part%-memory}
here=$(cd "$(dirname "$0")" && pwd)
g=$here/guarantees.eldprov
[ -f "$g" ] || g=$here/../guarantees.eldprov
[ -x "$build/eldprov" ] && [ -f "$g" ] && [ -f "$here/$root.olang" ] && grep -q "^# ==== $part\$" "$g" || { echo "usage, from oann's root: sh check.sh ELDPROV_BUILD PART; parts:"; grep -h '^# ==== ' "$g" | cut -c8-; exit 2; }
trap 'rm -f "spec_$root.eldprov" "spec_$root.olang"' EXIT
{ echo "eldprov 1"; awk -v p="$part" '/^# ==== /{on = $3 == p} on' "$g"; } > "spec_$root.eldprov"
cp "$here/$root.olang" "spec_$root.olang"
PATH="$build:$PATH" ELDPROV_JOBS=${ELDPROV_JOBS:-1} ELDPROV_CLAIM_TIMEOUT=${ELDPROV_CLAIM_TIMEOUT:-240} "$build/eldprov" check "spec_$root.eldprov" "spec_$root.olang"
