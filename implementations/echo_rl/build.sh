#!/usr/bin/env bash
set -euo pipefail
dest=$1
mkdir -p "$dest"
python3 implementations/echo_rl/build.py "$dest/driver.cc"
g++ -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 -Iimplementations/echo_rl \
  "${@:2}" "$dest/driver.cc" -o "$dest/sim" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
sha256sum "$dest/sim"
