#!/bin/sh
# Runs Eldprov on speech/parakeetfile.olang, speech/parakeet.olang and speech/hotword.olang against guarantees.eldprov (written blind by the
# spec thread: never edit it). Usage, from oann's root: sh PATH/check.sh ELDPROV_BUILD convert|convert-memory|listen|listen-memory|hotword|hotword-memory|hotput
set -e
build=$1
part=$2
root=${part%-memory}
here=$(cd "$(dirname "$0")" && pwd)
g=$here/guarantees.eldprov
[ -f "$g" ] || g=$here/../guarantees.eldprov
[ -x "$build/eldprov" ] && [ -f "$g" ] && [ -f "$here/$root.olang" ] || { echo "usage, from oann's root: sh check.sh ELDPROV_BUILD convert|convert-memory|listen|listen-memory|hotword|hotword-memory|hotput"; exit 2; }
trap 'rm -f "parakeet_$root.eldprov" "parakeet_$root.olang"' EXIT
{ echo "eldprov 1"; awk -v p="$part" '/^# ==== /{on = $3 == p} on' "$g"; } > "parakeet_$root.eldprov"
cp "$here/$root.olang" "parakeet_$root.olang"
PATH="$build:$PATH" ELDPROV_JOBS=${ELDPROV_JOBS:-1} ELDPROV_CLAIM_TIMEOUT=${ELDPROV_CLAIM_TIMEOUT:-240} "$build/eldprov" check "parakeet_$root.eldprov" "parakeet_$root.olang"
