#!/bin/bash
#-----------------------------------------------------------------------------
# Run ring R3 ENTIRELY on the D: external drive (/mnt/d), so no write ever
# touches the full C: drive that backs the WSL ext4 disk.
#
# PREREQUISITE (one-time, needs your password):
#     sudo mkdir -p /mnt/d && sudo mount -t drvfs D: /mnt/d
#
# Then just run:  bash run_R3_on_D.sh
#-----------------------------------------------------------------------------
source /opt/openfoam11/etc/bashrc 2>/dev/null   # OF bashrc is not 'set -u' safe

SRC=/home/zhizhi/OpenFOAM/zhizhi-11/run/nf_plume_thesis/nf_plume_ringtest
DEST=/mnt/d/openfoam_runs/nf_plume_ringtest

# --- guard: D: must be mounted and writable ---
if ! mountpoint -q /mnt/d 2>/dev/null && ! touch /mnt/d/.wtest 2>/dev/null; then
    echo "*** /mnt/d is not mounted. First run (with your password):"
    echo "    sudo mkdir -p /mnt/d && sudo mount -t drvfs D: /mnt/d"
    exit 1
fi
rm -f /mnt/d/.wtest

mkdir -p "$DEST"
cd "$DEST" || exit 1
LOG="$DEST/run_R3.log"
step(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die(){  echo "[$(date '+%F %T')] *** FAILED: $* (see log.* )" | tee -a "$LOG"; exit 1; }

# --- stage the case skeleton onto D: (skeleton only; heavy files generated here) ---
step "staging case skeleton -> $DEST"
cp -r "$SRC/system" "$SRC/constant" "$SRC/0.orig" "$SRC/generate_ring.py" "$SRC/analysis" "$DEST/" 2>>"$LOG"

# R3 spec
RING=R3; M=6; LVL=1; MDT=0.011; TEND=3.69; WPHY=0.0531; NP=8
step "START $RING on D:  pid=$$  m=$M lvl=$LVL maxDt=$MDT endTime=$TEND inflow=-$WPHY np=$NP"

# 1) IC
if [ ! -f initialU_data/U.raw ]; then
    step "generate_ring.py --ring $RING"
    python3 generate_ring.py --ring "$RING" --outdir initialU_data >>"$LOG" 2>&1 || die "generate_ring"
fi
step "IC ready: $(ls -la initialU_data/U.raw | awk '{print $5" bytes"}')"

# 2) mesh
step "blockMesh"; blockMesh >log.blockMesh 2>&1 || die "blockMesh"
for i in $(seq 1 "$LVL"); do
    step "topoSet ($i/$LVL)";       topoSet >log.topoSet 2>&1 || die "topoSet"
    step "refineHexMesh ($i/$LVL)"; refineHexMesh coreShell -overwrite >log.refineHexMesh 2>&1 || die "refineHexMesh"
done
step "checkMesh"; checkMesh -constant >log.checkMesh 2>&1 || die "checkMesh(exec)"
grep -q "Mesh OK" log.checkMesh || die "checkMesh: Mesh NOT OK"
step "mesh cells: $(grep -m1 'cells:' log.checkMesh | awk '{print $2}')"

# 3) time controls
foamDictionary system/controlDict -entry endTime   -set "$TEND" >/dev/null
foamDictionary system/controlDict -entry maxDeltaT -set "$MDT"  >/dev/null

# 4) seed
step "prepare 0/ and seed m=$M"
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
step "SOLVE: foamRun -solver incompressibleFluid (parallel; hours)"
mpirun -np "$NP" foamRun -solver incompressibleFluid -parallel >log.foamRun 2>&1 || die "foamRun"

# 6) reconstruct
step "reconstructPar"; reconstructPar >log.reconstructPar 2>&1 || die "reconstructPar"
step "SOLVE+RECON DONE $RING  last time=$(foamListTimes | tail -1)"

# 7) post-processing (non-fatal: the solve data is already safe on disk)
step "post: foamPostProcess -func Q"
foamPostProcess -func Q >log.post_Q 2>&1 || step "WARN: Q post failed (see log.post_Q)"
step "post: foamPostProcess -func maxQOnPlanes (azimuthal Q sampling)"
foamPostProcess -func maxQOnPlanes >log.post_maxQOnPlanes 2>&1 || step "WARN: maxQOnPlanes failed"
step "post: conv_analyze.py (growth rate of seeded m=$M vs grid m=4)"
python3 analysis/conv_analyze.py . "$M" >log.conv_analyze 2>&1 || step "WARN: conv_analyze failed"
step "ALL DONE $RING on D:  ->  everything is in $DEST (safe to unplug D: after copying/inspecting)"
