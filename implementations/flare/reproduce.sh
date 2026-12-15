#!/usr/bin/env bash
# Run from the repository root in a clean disposable Linux checkout.
# Keep the frozen test policy checks in place. The default replays the published checkpoints.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
F=implementations/flare
S=implementations/echo_rl
D=$(mktemp -d)
jobs=${JOBS:-6}
echo "Scratch space $D"
mkdir -p "$D/tables"
python3 -m implementations.flare.prepare "$D"
bash "$S/build.sh" "$D" ${CXXFLAGS:-}
python3 -m implementations.echo_rl.followup short "$D/rapid.cc"
g++ ${CXXFLAGS:-} -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 -Iimplementations/echo_rl "$D/rapid.cc" -o "$D/rapid" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
bash "$F/build.sh" "$D"
if [[ ${REFIT:-0} == 1 ]]; then
python3 $S/simulate.py "$D" dev base fast adaptive --jobs "$jobs" --channels p10 p25
python3 $S/simulate.py "$D" dev old short/mc/1/old.dat/0.1 --exe rapid --jobs "$jobs" --channels p10 p25
python3 -m implementations.flare.run "$D" dev scout r2/rule/2/-/0 r3/rule/3/-/0 w2/mc/2/old.dat/0.10 w3/mc/3/old.dat/0.1 --jobs "$jobs" --channels p10 p25 >$D/scoutlog

python3 -m implementations.flare.run "$D" train train2 gather/rule/2/-/0 --jobs "$jobs" --end 320 --channels p10 p25 switch >$D/gather2
python3 -m implementations.flare.run "$D" train train3 gather/rule/3/-/0 --jobs "$jobs" --start 320 --channels p10 p25 switch >$D/gather3

python3 -m implementations.flare.fit "$D/new"
python3 -m implementations.flare.switch_fit
cp review/Flare/models/{new,switch}.dat "$D/"
names=()
for b in 2 3; do for x in 00 04 10 18; do names+=("b${b}m${x}/mc/$b/new.dat/0.$x"); done;done
python3 -m implementations.flare.run "$D" dev grid "${names[@]}" --channels p10 p25 --jobs "$jobs" >$D/gridlog

cp "$D"/{base,old}.csv "$D/tables/"
cp "$D"/new/{grid,scout}.csv "$D/tables/"
python3 -m implementations.flare.select "$D/tables"
else
cp review/Flare/models/{new,switch}.dat "$D/"
fi
python3 $S/simulate.py "$D" test reference fast adaptive --jobs "$jobs" >"$D/reflog"
python3 $S/simulate.py "$D" test short short/mc/1/old.dat/0.1 --exe rapid --jobs "$jobs" >"$D/shortlog"

mapfile -t arms < <(python3 -c 'import json; print(*json.load(open("review/Flare/selected.json"))["arms"],sep="\n")')
python3 -m implementations.flare.run "$D" test proposed "${arms[@]}" --jobs "$jobs" >"$D/proposedlog"

bash "$F/build.sh" "$D" --with-switch
mkdir -p "$D/study"
ln -sf "$D/sgsim" "$D/study/sim"
ln -sf "$D/switch.dat" "$D/study/switch.dat"
ln -sfn "$D/traces" "$D/study/traces"
mapfile -t sg < <(python3 -c 'import json; print(*json.load(open("review/Flare/selected.json"))["switch"],sep="\n")')
python3 $S/simulate.py "$D/study" test switch "${sg[@]}" sgnow/sgnow/1/switch.dat/0 --channels p10 p25 --jobs "$jobs" >"$D/sglog"

python3 $S/simulate.py "$D" test native aodv olsr --jobs "$jobs" --channels p10 p25 >"$D/nativelog"

mkdir -p "$D/extra"; ln -sfn "$D/traces" "$D/extra/traces"
python3 -B -m implementations.flare.extra "$D/extra/full.cc"
g++ ${CXXFLAGS:-} -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 "$D/extra/full.cc" -o "$D/extra/sim" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
python3 $S/simulate.py "$D/extra" test matched cap/cap/3/-/0 fr/fr/3/-/0 --jobs "$jobs" --channels p10 p25 >"$D/extraLog"


mkdir -p "$D/lit"; ln -sfn "$D/traces" "$D/lit/traces"
python3 -B -m implementations.flare.literature "$D/lit/full.cc"
g++ ${CXXFLAGS:-} -std=c++20 -O2 -Wall -Wextra -Iimplementations/echo_ns3 "$D/lit/full.cc" -o "$D/lit/sim" -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
python3 $S/simulate.py "$D/lit" test literature geo/geo/1/-/0 geor/geor/3/-/0 evo/evo/1/-/0 evor/evor/3/-/0 --jobs "$jobs" --channels p10 p25 >"$D/litLog"

cp "$D"/{reference,short,native}.csv "$D/new/proposed.csv" "$D/study/switch.csv" "$D/extra/matched.csv" "$D/lit/literature.csv" "$D/tables/"
python3 -m implementations.flare.analyze "$D/tables"
python3 -m implementations.flare.figures
python3 -m implementations.flare.chart

bash "$F/profiles.sh" "$D"
python3 -m implementations.flare.profile_stats "$D"
python3 -m implementations.flare.transfer_plot
python3 -m unittest discover -v -s tests/flare
