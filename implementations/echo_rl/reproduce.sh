#!/usr/bin/env bash
# Run from the project root in a clean checkout. Rewrites the EchoRL archives.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-python3}
jobs=${JOBS:-8}
D=$(mktemp -d)
echo "Scratch directory $D"
src=implementations/echo_rl
out=review/EchoRL
test "$(pkg-config --modversion ns3-core)" = 3.46
"$py" -B -m implementations.echo_rl.prepare "$D/traces"
bash "$src/build.sh" "$D"
simulate(){
    "$py" -B "$src/simulate.py" "$D" "$@" --jobs "$jobs"
}
if [[ "${FROZEN:-0}" == 1 ]]; then
    cp "$out/models/q1.dat" "$D/"
else
    simulate train round1 initial/rule/mix/-/0 --end 512
    "$py" -B -m implementations.echo_rl.fit 1 --source "$D"
    cp "$out/models/q1.dat" "$D/"
    simulate train round2 improve/mc/mix/q1.dat/0.04 --start 512
    "$py" -B -m implementations.echo_rl.fit 2 --source "$D"
fi
cp "$out/models/q2.dat" "$D/"
for i in 1 2; do
    candidates=()
    for b in 1 2; do
        for m in 0 4 10; do
            cut=$(printf '0.%02d' "$m")
            candidates+=("s${i}b${b}m${m}/mc/$b/q$i.dat/$cut")
        done
    done
    simulate dev "valid$i" "${candidates[@]}"
done
simulate dev controls adaptive fast light two/rule/2/-/0 early/early/2/-/0
"$py" -B -m implementations.echo_rl.select_model --source "$D"
simulate test reference expanded mutual redirect adaptive light fast aodv olsr two/rule/2/-/0 early/early/2/-/0
mapfile -t arms < <("$py" -c 'import json; print(*json.load(open("review/EchoRL/selected.json"))["arms"],sep="\n")')
simulate test learned "${arms[@]}"
"$py" -B -m implementations.echo_rl.followup keys "$D/traces"
"$py" -B -m implementations.echo_rl.followup short "$D/rapid.cc"
g++ -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 -Iimplementations/echo_rl \
  "$D/rapid.cc" -o "$D/rapid" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
simulate confirm confirm adaptive light fast q1/mc/1/q1.dat/0.1
simulate confirm short short/mc/1/q1.dat/0.1 rapid/rule/1/-/0 --exe rapid
cmp "$D/traces/confirm_keys.csv" "$out/confirm_keys.csv"
"$py" -B -m implementations.echo_rl.analyze --source "$D"
"$py" -B tests/echo_rl/replay.py "$D"
"$py" -B -m unittest discover -s tests/echo_rl -v
"$py" -B -m implementations.echo_rl.figures
