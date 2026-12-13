#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?path to pinned 2fast2lamaa}")
out=$(realpath -m "${2:?new build directory}")
bridge=$(realpath "$(dirname "$0")/replay.cpp")
test "$(git -C "$src" rev-parse HEAD)" = fbeb70b3d658e955400f36272253ac403cf50652
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
mkdir "$out"
cd "$out"
read -ra includes <<<"$(pkg-config --cflags eigen3)"
for file in "$src/src/lib/state.cpp" "$src/src/lib/lidar_odometry.cpp" "$bridge"; do
    "${CXX:-g++}" -std=c++17 -O1 -g0 -DNDEBUG -pthread "${includes[@]}" \
        "-I$src/include" "-I$src/external_lib" -c "$file" -o "$(basename "$file").o"
done
"${CXX:-g++}" -o odometry ./*.o -lceres -lglog -lgflags -pthread
