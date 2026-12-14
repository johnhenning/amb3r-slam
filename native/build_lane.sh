#!/bin/sh
set -eu
output=$1
shift
if [ -n "${RUNTIME_INCLUDE:-}" ]; then
    set -- "$@" -DUSE_ROBOTICS_RUNTIME -I"$RUNTIME_INCLUDE"
fi
"${CXX:-c++}" -std=c++20 -O3 -Wall -Wextra -pthread \
  -I"${OPENCV_INCLUDE:-/usr/include/opencv4}" native/lane.cpp "$@" \
  -lopencv_video -lopencv_calib3d -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -o "$output"
