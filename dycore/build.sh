#!/bin/sh
# The dynamical core: the test program and the shared library the Julia driver loads.
# Windows: MSYS2 UCRT64 gfortran.
set -e
cd "$(dirname "$0")"
[ -d /c/msys64/ucrt64/bin ] && export PATH=/c/msys64/ucrt64/bin:$PATH
mkdir -p build
SRC="src/grid.f90 src/dynamics.f90 src/capi.f90"
FLAGS="-O3 -fopenmp -ffree-line-length-none -Jbuild"
gfortran $FLAGS -o build/test_dycore $SRC test/test_dycore.f90
case "$(uname -s)" in
  MINGW*|MSYS*) gfortran $FLAGS -march=native -shared -static-libgfortran -static-libgcc -o build/libmonsoon.dll $SRC ;;
  *) gfortran $FLAGS -shared -fPIC -o build/libmonsoon.so $SRC ;;
esac
