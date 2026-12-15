#!/usr/bin/env bash
set -euo pipefail
D=$1
mkdir -p "$D"
name=flare
if [[ "${2:-}" == --with-switch ]]; then name=sgsim; fi
python3 -B -m implementations.flare.build "$D/flare.cc" "${@:2}"
g++ ${CXXFLAGS:-} -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 -Iimplementations/flare \
    "$D/flare.cc" -o "$D/$name" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
sha256sum "$D/$name"
