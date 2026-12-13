#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?path to pinned open_vins}")
out=$(realpath -m "${2:?new build directory}")
bridge=$(realpath "$(dirname "$0")/replay.cpp")
test "$(git -C "$src" rev-parse HEAD)" = 69488123ed9362dd44b6f28e7f4680abbff1442b
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
mkdir "$out"
cd "$out"
flags=(-std=c++17 -O1 -g0 -DNDEBUG -DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0
       "-I$src/ov_core/src" "-I$src/ov_msckf/src" "-I$src/ov_init/src")
read -ra includes <<<"$(pkg-config --cflags eigen3 opencv4)"
# Exclude simulator, tests and example mains.
mapfile -t sources < <(git -C "$src" ls-files 'ov_core/src/*.cpp' 'ov_init/src/*.cpp' 'ov_msckf/src/*.cpp' |
    grep -Ev '/(test_|ros|run_|Simulator|dummy)' | sort)
for file in "${sources[@]}"; do
    "${CXX:-g++}" "${flags[@]}" "${includes[@]}" -c "$src/$file" -o "$(basename "$file").o"
done
"${CXX:-g++}" "${flags[@]}" "${includes[@]}" -c "$bridge" -o replay.o
"${CXX:-g++}" -o openvins ./*.o -lopencv_imgcodecs -lopencv_calib3d -lopencv_video \
    -lopencv_features2d -lopencv_imgproc -lopencv_core -lboost_filesystem -lboost_thread \
    -lboost_system -lceres -lglog -lgflags -lpthread
