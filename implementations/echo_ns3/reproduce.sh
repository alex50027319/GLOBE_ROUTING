#!/usr/bin/env bash
# From repository root. Ubuntu 26.04, libns3-dev 3.46, g++ 15.2, Python analysis env.
set -euo pipefail
work=$(mktemp -d)
echo "Scratch directory $work"
py=${PYTHON:-python3}
jobs=${JOBS:-6}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
src=implementations/echo_ns3
test "$(pkg-config --modversion ns3-core)" = 3.46
g++ -std=c++20 -O2 -Wall -Wextra "$src/experiment.cc" -o "$work/ns" \
    -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
g++ -std=c++20 -O2 tests/echo_ns3/check.cc -lns3-core -o "$work/check_model"
"$py" -B -m implementations.echo_ns3.prepare dev 4 "$work/dev"
"$work/check_model" "$work/dev/weights" > "$work/inference.txt"
"$py" -B -c 'import sys,numpy as np; np.testing.assert_allclose(np.loadtxt(sys.argv[1]),np.loadtxt("tests/echo_ns3/inference.txt"),atol=1e-6)' "$work/inference.txt"
"$py" -B tests/echo_ns3/smoke.py "$work/ns" "$work/dev/weights"
run_arm(){
    local split=$1
    local file=$2
    shift 2
    "$py" -B "$src/run.py" "$work/ns" "$work/$split" "$work/$file.csv" --jobs "$jobs" "$@"
}
run_arm dev dev-final
"$py" -B -m implementations.echo_ns3.prepare test 48 "$work/test"
run_arm test test
run_arm test wide --channels soft --policies wide
"$py" -B -m implementations.echo_ns3.prepare check 24 "$work/check"
run_arm check extra --policies rescue redirect wide adaptive light fast
# Compare before replacing any archived data. Differences can arise with different
# ns-3 packages or floating point builds and should be inspected first.
for name in dev test wide extra; do
    raw=$name
    if [[ "$name" == dev ]]; then raw=dev-final; fi
    gzip -dc "review/EchoNS3/$name.csv.gz" | cmp - "$work/$raw.csv"
done
"$py" -B -m unittest discover -s tests/echo_ns3 -v
echo "All runs matched. Local CSV files in $work"
