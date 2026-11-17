#!/bin/sh
# All forecasts of the physics-based model: every start with physics, every
# fourth one also without (the ablation). Skips forecasts already made.
set -e  # a forecast that blows up stops the run
cd "$(dirname "$0")/.."
[ -d /c/msys64/ucrt64/bin ] && export PATH="$PATH:/c/msys64/ucrt64/bin"   # libgomp for the core on Windows
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
i=0
for f in run/init/*.bin; do
  tag=$(basename "$f" .bin)
  [ -f run/fc/phys/$tag.bin ] || julia -t 8 physics/forecast.jl run --init "$f" --out run/fc/phys/$tag.bin --days 10
  if [ $((i % 4)) -eq 0 ] && [ ! -f run/fc/dry/$tag.bin ]; then
    julia -t 8 physics/forecast.jl run --init "$f" --out run/fc/dry/$tag.bin --days 10 --no-physics
  fi
  i=$((i + 1))
done
