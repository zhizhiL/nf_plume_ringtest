#!/bin/bash
#-----------------------------------------------------------------------------
# Unattended driver for ring R3 (alpha=0.4, Gamma=5040, seed m=6) on OpenFOAM 11.
# Halts on any gate failure (unlike Allrun). Detached-safe. All progress -> run_R3.log
#-----------------------------------------------------------------------------
CASE=/home/zhizhi/OpenFOAM/zhizhi-11/run/nf_plume_thesis/nf_plume_ringtest
cd "$CASE" || exit 1
source /opt/openfoam11/etc/bashrc 2>/dev/null   # note: OF bashrc is not 'set -u' safe

LOG="$CASE/run_R3.log"
step(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die(){  echo "[$(date '+%F %T')] *** FAILED: $* (see log.* )" | tee -a "$LOG"; exit 1; }

# R3 spec (see README table)
RING=R3; M=6; LVL=1; MDT=0.011; TEND=3.69; WPHY=0.0531; NP=8

step "START $RING  pid=$$  m=$M lvl=$LVL maxDt=$MDT endTime=$TEND inflow=-$WPHY np=$NP"

# 1) initial condition (.raw meridional field)
#    Validate an existing U.raw against its header (guards against a half-written
#    file left by a crash/shutdown mid-generation) and regenerate if incomplete.
NEED_IC=1
if [ -f initialU_data/U.raw ]; then
    read NXH NYH NPH _ < <(head -1 initialU_data/U.raw)
    EXP=$(( NXH*NYH*NPH + 2 ))
    ACT=$(wc -l < initialU_data/U.raw)
    if [ "$ACT" -eq "$EXP" ]; then NEED_IC=0
    else step "existing U.raw incomplete ($ACT/$EXP lines) -> regenerating"; fi
fi
if [ "$NEED_IC" -eq 1 ]; then
    rm -rf initialU_data
    step "generate_ring.py --ring $RING"
    python3 generate_ring.py --ring "$RING" --outdir initialU_data >>"$LOG" 2>&1 || die "generate_ring"
fi
step "IC ready: $(ls -la initialU_data/U.raw | awk '{print $5" bytes"}')"

# 2) base mesh + local core refinement
step "blockMesh"; blockMesh >log.blockMesh 2>&1 || die "blockMesh"
for i in $(seq 1 "$LVL"); do
    step "topoSet ($i/$LVL)";        topoSet >log.topoSet 2>&1 || die "topoSet"
    step "refineHexMesh ($i/$LVL)";  refineHexMesh coreShell -overwrite >log.refineHexMesh 2>&1 || die "refineHexMesh"
done
step "checkMesh"; checkMesh -constant >log.checkMesh 2>&1 || die "checkMesh(exec)"
grep -q "Mesh OK" log.checkMesh || die "checkMesh: Mesh NOT OK"
step "mesh cells: $(grep -m1 'cells:' log.checkMesh | awk '{print $2}')"

# 3) per-ring time controls
foamDictionary system/controlDict -entry endTime   -set "$TEND" >/dev/null
foamDictionary system/controlDict -entry maxDeltaT -set "$MDT"  >/dev/null

# 4) fresh 0/, set co-moving inflow, seed azimuthal mode m
step "prepare 0/ and seed"
rm -rf 0 && cp -r 0.orig 0
foamDictionary 0/U -entry "boundaryField.rightBoundary.value" -set "uniform (-$WPHY 0 0)" >/dev/null
readToroidalRaw -X initialU_data/X.raw -Y initialU_data/Y.raw \
                -phi initialU_data/phi.raw -U initialU_data/U.raw \
                -perturb -m "$M" -eps 0.001 -phaseDeg 7.5 >log.readToroidalRaw 2>&1 || die "readToroidalRaw"
grep -q "Wrote 0/U" log.readToroidalRaw || die "seed: 0/U not written"
step "seeded: $(grep -m1 'Ux range' log.readToroidalRaw)"

# 5) decompose + solve
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set "$NP" >/dev/null
step "decomposePar (np=$NP)"; decomposePar >log.decomposePar 2>&1 || die "decomposePar"
step "SOLVE: foamRun -solver incompressibleFluid (parallel, this runs for hours)"
mpirun -np "$NP" foamRun -solver incompressibleFluid -parallel >log.foamRun 2>&1 || die "foamRun"

# 6) reconstruct for post-processing
step "reconstructPar"; reconstructPar >log.reconstructPar 2>&1 || die "reconstructPar"
step "DONE $RING  last time=$(foamListTimes | tail -1)"
