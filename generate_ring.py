#!/usr/bin/env python3
"""
Norbury vortex-ring initial condition (physical units, co-moving frame) for the
R1-R4 azimuthal-instability tests. Parameterised by ring name.

  Gamma[m2/s] = Omega * L^3 * J(alpha)   (J = r-weighted normalised core area)
  W_phy       = alpha^2 * L^2 * Omega * W_norbury   (co-moving inflow = -W_phy)

Omega calibrated so each ring hits its target Gamma (verified: a=0.4,Omega=1260 -> 5041 mm2/s).

Usage:  generate_ring.py --ring R1 [--outdir initialU_data]
"""
import sys, os, argparse
import numpy as np
from scipy import special
from matplotlib.path import Path

PRECISION = np.float32
LENGTH_SCALE = 0.02   # m  (ring radius = 1 -> R0 = 0.02 m nominal)

# --- Norbury tabulated coefficients + calibrated Omega per ring ---
#   an        : core-boundary Fourier coefficients (shape)
#   W_norbury : dimensionless propagation speed U-bar(alpha)
#   Omega     : strength knob calibrated for the target Gamma
#   grid Nx,Ny: meridional .raw resolution (finer for the thinner alpha=0.2 core)
RINGS = {
    # ring : alpha, Gamma_mm2s, Omega,   Wnorb ,  an
    "R1": dict(alpha=0.2, Gamma=5040, Omega=5019.1, Wnorb=0.8488,
               an=[0.1999,-0.0005,-0.0067,0.0005,0.0001], Nx=540, Ny=360),
    "R2": dict(alpha=0.2, Gamma=8400, Omega=8365.2, Wnorb=0.8488,
               an=[0.1999,-0.0005,-0.0067,0.0005,0.0001], Nx=540, Ny=360),
    "R3": dict(alpha=0.4, Gamma=5040, Omega=1259.8, Wnorb=0.6586,
               an=[0.3991,-0.005,-0.0379,0.0059,0.0018,-0.0009,0.0001,0.0001], Nx=270, Ny=180),
    "R4": dict(alpha=0.4, Gamma=8400, Omega=2099.7, Wnorb=0.6586,
               an=[0.3991,-0.005,-0.0379,0.0059,0.0018,-0.0009,0.0001,0.0001], Nx=270, Ny=180),
}

ap = argparse.ArgumentParser()
ap.add_argument("--ring", required=True, choices=list(RINGS))
ap.add_argument("--outdir", default="initialU_data")
A = ap.parse_args()
P = RINGS[A.ring]
os.makedirs(A.outdir, exist_ok=True)

alpha = P["alpha"]; Omega = P["Omega"]; W_norbury = P["Wnorb"]
an = np.array(P["an"]); Nx = P["Nx"]; Ny = P["Ny"]
Lx_min, Lx_max, Ly_max, Ly_min = -11.0, 4.0, 10, 1e-3
W_phy = (alpha**2)*(LENGTH_SCALE**2)*Omega*W_norbury
print(f"[{A.ring}] alpha={alpha} Gamma={P['Gamma']}mm2/s Omega={Omega} "
      f"W_phy={W_phy*1e3:.2f}mm/s (co-moving inflow=-{W_phy:.4f}) grid={Nx}x{Ny}")

# ---- vortex-patch boundary (normalised -> physical) ----
pv = np.linspace(0, 2*np.pi, 500)
core = np.sum(an*np.cos(np.arange(len(an))*pv[:, None]), axis=1)
x_core = (core*np.sin(pv))*LENGTH_SCALE
y_core = (1 + core*np.cos(pv))*LENGTH_SCALE

# ---- grids ----
x_phy = np.linspace(Lx_min*LENGTH_SCALE, Lx_max*LENGTH_SCALE, Nx)
y_phy = np.linspace(Ly_min*LENGTH_SCALE, Ly_max*LENGTH_SCALE, Ny)
X_phy, Y_phy = np.meshgrid(x_phy, y_phy)
x_int = np.linspace(Lx_min*LENGTH_SCALE, Lx_max*LENGTH_SCALE, Nx-1)
y_int = np.linspace(Ly_min*LENGTH_SCALE, Ly_max*LENGTH_SCALE, Ny-1)
Xi, Yi = np.meshgrid(x_int, y_int)
ip = np.vstack([Xi.ravel(), Yi.ravel()]).T
dxi, dyi = np.diff(x_int)[0], np.diff(y_int)[0]
upper = Path(np.vstack([x_core, y_core]).T).contains_points(ip)
up = ip[upper]; mp = np.copy(up); mp[:, 1] = -mp[:, 1]
inside = np.vstack([up, mp])
print(f"  core interior integration points: {len(up)} (x2 mirrored)")

# ---- streamfunction via axisymmetric Green's function ----
rt = Y_phy.flatten().astype(PRECISION); xt = X_phy.flatten().astype(PRECISION)
rp = np.abs(inside[:, 1]).astype(PRECISION); xp = inside[:, 0].astype(PRECISION)
R1 = (xp - xt[:, None])**2 + (rp - rt[:, None])**2
R2 = (xp - xt[:, None])**2 + (rp + rt[:, None])**2
ks = 1 - R1/R2; kk = np.sqrt(ks)
dG = np.sqrt(rp*rt[:, None])*((2/kk - kk)*special.ellipk(ks).astype(PRECISION)
                              - 2*special.ellipe(ks)/kk).astype(PRECISION)/(2*np.pi)
psi = Omega*np.sum((dG/2)*rp*dxi*dyi, axis=1) - W_phy*(rt**2)/2
psi = psi.reshape(X_phy.shape)
x_psi = x_phy.copy(); y_psi = np.hstack([-y_phy[::-1], y_phy])
mirror_psi = np.vstack([psi[::-1], psi])
middle = y_psi.shape[0] // 2
y_psi = np.insert(y_psi, middle, 0); mirror_psi = np.insert(mirror_psi, middle, 0, axis=0)

def velocity(xu, yu, pu):
    dx = xu[1]-xu[0]; dy = yu[-1]-yu[-2]
    px = np.gradient(pu, dx, axis=1); py = np.gradient(pu, dy, axis=0)
    Uxu = py[1:]/yu[1:, None]; Uxu = np.vstack([Uxu[0], Uxu])
    Uyu = -px/yu[:, None]
    Ux = np.vstack([Uxu[::-1], Uxu]); Ux = np.insert(Ux, middle, Ux[middle, :], axis=0)
    Uy = np.vstack([-Uyu[::-1], Uyu]); Uy = np.insert(Uy, middle, 0, axis=0)
    return Ux, Uy
Ux_phy, Uy_phy = velocity(x_phy, y_phy, psi)

N_phi = 361
az = np.linspace(0, np.pi, N_phi)
UX = Ux_phy.T; UY = Uy_phy.T
cph = np.cos(az)[None, None, :]; sph = np.sin(az)[None, None, :]
ux = np.repeat(UX[:, :, None], N_phi, axis=2)
uy = np.repeat(UY[:, :, None], N_phi, axis=2)*cph
uz = np.repeat(UY[:, :, None], N_phi, axis=2)*sph
X2 = x_psi.astype(np.float64); Y2 = y_psi.astype(np.float64); phi = az.astype(np.float64)
Nxo, Nyo, Npo = ux.shape
speed = np.sqrt(Ux_phy**2 + Uy_phy**2)
print(f"  peak |U| = {speed.max():.5f} m/s")

def write_axis(path, arr):
    with open(path, "w") as f:
        f.write(f"{arr.size}\n"); np.savetxt(f, arr, fmt="%.16e")
def write_U(path):
    with open(path, "w") as f:
        f.write(f"{Nxo} {Nyo} {Npo}\n")
        f.write("# order: iX in [0..Nx), iY in [0..Ny), iP in [0..Nphi); phi fastest\n")
        for iX in range(Nxo):
            for iY in range(Nyo):
                np.savetxt(f, np.column_stack([ux[iX, iY, :], uy[iX, iY, :], uz[iX, iY, :]]),
                           fmt="%.9e %.9e %.9e")
write_axis(os.path.join(A.outdir, "X.raw"), X2)
write_axis(os.path.join(A.outdir, "Y.raw"), Y2)
write_axis(os.path.join(A.outdir, "phi.raw"), phi)
write_U(os.path.join(A.outdir, "U.raw"))
print(f"  wrote X/Y/phi/U .raw to {A.outdir}  (shape {Nxo}x{Nyo}x{Npo})")
