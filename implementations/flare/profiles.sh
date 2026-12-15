#!/usr/bin/env bash
# $1 is a scratch directory containing the base trace weights.
set -euo pipefail
D=$1
export PYTHONDONTWRITEBYTECODE=1
compile_arm() {
    local dir="$D/profiles/$1"
    g++ ${CXXFLAGS:-} -std=c++20 -O2 -Wall -Wextra "$dir/profile.cc" -o "$dir/sim" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
}
if [[ "${2:-}" != '--sweep-only' ]];then
    python3 -m implementations.flare.profiles "$D/profiles"
    compile_arm xu
    compile_arm xue
    python3 -m implementations.flare.profile_run "$D" "$D/profiles.csv"
fi
python3 -m implementations.flare.profiles "$D/profiles" --sweep
for j in side{400,600,1000,1200} speed{5,10,40,60};do
    cmp "$D/profiles/$j/profile.cc" "$D/profiles/xu/profile.cc"
    ln -sf "$D/profiles/xu/sim" "$D/profiles/$j/sim"
done
for type in range nodes;do
    ids=()
    for j in "$D"/profiles/"$type"*;do
        compile_arm "$(basename "$j")" &
        ids+=($!)
    done
    for proc in "${ids[@]}"; do wait "$proc"; done
done
python3 -m implementations.flare.profile_run "$D" "$D/sweep.csv" --sweep
