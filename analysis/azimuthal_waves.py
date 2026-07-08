#!/usr/bin/env python3
"""
Azimuthal-wave extraction for the co-moving vortex-ring plume (nf_plume_a04_280).

Pipeline (native OpenFOAM route):
  1. foamPostProcess -func Q            -> Q field in each time dir
  2. foamPostProcess -func maxQOnPlanes -> postProcessing/maxQOnPlanes/<t>/plane_<deg>.{raw,xy}
  3. THIS SCRIPT                        -> r(phi,t) core centroids, azimuthal mode
                                          spectrum a_m(t), and m=7 growth rate.

Geometry: ring axis = x. Each cutting plane contains the x-axis; its normal is
(0, -sin a, cos a) for base azimuth a in [0,180). A plane is split into its two
half-planes (in-plane radial sign s = y*cos a + z*sin a) giving two azimuth
samples at a and a+180 -> 72 uniform azimuths over [0,360).

On each half-plane the vortex core is located as the Q>0-weighted centroid
(Q peaks sharply at the core, exactly as in the reference extract_centroidQ_*.py).
  r(phi)  = sqrt(y_c^2 + z_c^2)   -> radial waviness of the ring
  x(phi)  = x_c                   -> axial (bending) waviness of the ring
A complex FFT over the 72 uniform azimuths yields mode amplitudes |a_m|.
The IC seeds m=7 (Widnall/MSTW); its |a_7(t)| slope gives the growth rate sigma.
"""
import os, glob, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
CASE      = os.path.dirname(os.path.abspath(__file__))
PP_DIR    = os.path.join(CASE, "postProcessing", "maxQOnPlanes")
OUT_DIR   = os.path.join(CASE, "azimu_out")
N_PLANES  = 36                      # base planes over [0,180)
N_AZ      = 2 * N_PLANES            # 72 azimuths over [0,360)
SEED_MODE = 7
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
def list_times():
    """Return sorted (float, dirname) for each sampled time dir."""
    out = []
    for d in os.listdir(PP_DIR):
        p = os.path.join(PP_DIR, d)
        if not os.path.isdir(p):
            continue
        try:
            out.append((float(d), d))
        except ValueError:
            continue
    return sorted(out)


def parse_az(fname):
    """Parse base azimuth (float deg) from 'plane_000' or 'plane_001p0' etc."""
    m = re.search(r"plane_([0-9p]+)", os.path.basename(fname))
    return float(m.group(1).replace("p", ".")) if m else None


def plane_files(tdir):
    """Map base-azimuth-degrees (float) -> filepath for a given time dir."""
    files = {}
    for f in glob.glob(os.path.join(PP_DIR, tdir, "plane_*")):
        a = parse_az(f)
        if a is not None:
            files[a] = f
    return files


def q_centroid(pts, Q):
    """Q>0-weighted centroid of a point cloud. Returns (x,y,z,sumQ) or None."""
    mask = Q > 0
    if not np.any(mask):
        return None
    w = Q[mask]
    sw = w.sum()
    if sw <= 0:
        return None
    c = (w[:, None] * pts[mask]).sum(axis=0) / sw
    return c[0], c[1], c[2], sw


def load_plane(fpath):
    """Load x,y,z,Q columns (skips '#' header). pandas C-engine ~10x faster than loadtxt."""
    a = pd.read_csv(fpath, sep=r"\s+", comment="#", header=None,
                    usecols=[0, 1, 2, 3], dtype=np.float64).to_numpy()
    if a.ndim == 1:
        a = a[None, :]
    return a[:, 0:3], a[:, 3]


# ----------------------------------------------------------------------------
def build_az_grid():
    """Discover the uniform azimuth grid from the plane filenames (half-planes at
    base and base+180). Works for any plane count / offset."""
    t0 = list_times()[0][1]
    azs = set()
    for a in plane_files(t0):
        azs.add(round(a % 360, 4)); azs.add(round((a + 180) % 360, 4))
    grid = np.array(sorted(azs))
    return grid


def extract_centroids():
    """Build r/x/sumQ arrays of shape (n_times, N_AZ) on the uniform azimuth grid."""
    times = list_times()
    if not times:
        raise SystemExit(f"No sampled time dirs under {PP_DIR}. Run pass 2 first.")
    az_deg = build_az_grid()
    n_az = len(az_deg)
    idx_of = {a: j for j, a in enumerate(az_deg)}

    R  = np.full((len(times), n_az), np.nan)
    X  = np.full((len(times), n_az), np.nan)
    SQ = np.full((len(times), n_az), np.nan)
    tvals = np.array([t for t, _ in times])

    for it, (tv, tdir) in enumerate(times):
        files = plane_files(tdir)
        for base_deg, fpath in files.items():
            pts, Q = load_plane(fpath)
            a = np.deg2rad(base_deg)
            s = pts[:, 1] * np.cos(a) + pts[:, 2] * np.sin(a)   # in-plane radial coord
            for sign, phi_deg in ((+1, round(base_deg % 360, 4)),
                                  (-1, round((base_deg + 180) % 360, 4))):
                sel = (sign * s) > 0
                if not np.any(sel):
                    continue
                c = q_centroid(pts[sel], Q[sel])
                if c is None:
                    continue
                xc, yc, zc, sq = c
                j = idx_of.get(phi_deg)
                if j is None:                       # nearest-grid fallback
                    j = int(np.argmin(np.abs(az_deg - phi_deg)))
                R[it, j]  = np.hypot(yc, zc)
                X[it, j]  = xc
                SQ[it, j] = sq
    return tvals, az_deg, R, X, SQ


def mode_transform(field):
    """Complex azimuthal rFFT per time. field: (n_t, n_az).
    Returns (A_complex, amp) each (n_t, n_az//2+1); amp is one-sided |a_m|.
    Missing azimuths filled with per-time mean before transforming."""
    f = field.copy()
    n_az = f.shape[1]
    for i in range(f.shape[0]):
        row = f[i]
        m = np.isnan(row)
        if not m.all():
            row[m] = np.nanmean(row)
    A = np.fft.rfft(f, axis=1) / n_az
    amp = np.abs(A).copy()
    amp[:, 1:] *= 2.0
    return A, amp


def envelope_growth(tvals, amp_m, tmax=None):
    """Growth rate of an OSCILLATING mode from the upper envelope (peaks of |a_m(t)|).
    A growing standing wave has |a_m| ~ exp(sigma t)|cos(omega t)|, so fit the peaks,
    not the raw signal. Returns dict or None."""
    y = np.asarray(amp_m, float)
    t = np.asarray(tvals, float)
    ok = np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if tmax is None:
        tmax = t[int(np.argmax(y))]              # up to global peak (pre/at saturation)
    # local maxima (peaks) of the envelope, within [0, tmax]
    pk = [i for i in range(1, len(y)-1)
          if y[i] >= y[i-1] and y[i] >= y[i+1] and t[i] <= tmax and t[i] > 0]
    if len(pk) < 2:                              # fall back to rise-to-first-peak
        i0 = 1
        ipk = int(np.argmax(y[t <= max(tmax, t[2])]))
        idx = np.arange(i0, ipk+1)
    else:
        idx = np.array(pk)
    if len(idx) < 2:
        return None
    sigma, b = np.polyfit(t[idx], np.log(y[idx]), 1)
    return dict(sigma=sigma, intercept=b, tpk=t[idx], ypk=y[idx],
                t0=t[idx][0], t1=t[idx][-1])


# ----------------------------------------------------------------------------
def main():
    tvals, az_deg, R, X, SQ = extract_centroids()
    n_t = len(tvals)
    n_az = len(az_deg)
    print(f"Loaded {n_t} times, {n_az} azimuths (spacing {360.0/n_az:.2f} deg). "
          f"azimuth coverage (mean valid/az): {np.mean(np.isfinite(R)):.2f}")

    # --- reference-parity centroid table ---
    with open(os.path.join(OUT_DIR, "azimu_centroids.csv"), "w") as fo:
        fo.write("time,azimuth_deg,r,x,sumQ\n")
        for it in range(n_t):
            for j in range(n_az):
                fo.write(f"{tvals[it]:.6g},{az_deg[j]:.2f},"
                         f"{R[it,j]:.8e},{X[it,j]:.8e},{SQ[it,j]:.8e}\n")

    # --- mean ring + wave decomposition ---
    Rbar = np.nanmean(R, axis=1)
    Xbar = np.nanmean(X, axis=1)
    dR = R - Rbar[:, None]
    dX = X - Xbar[:, None]

    # Widnall/MSTW is a BENDING wave -> axial displacement dX is the primary
    # observable; radial dR is secondary (and here noise-dominated).
    Ax_c, amp_x = mode_transform(dX)   # axial (bending) wave
    Rd_c, amp_r = mode_transform(dR)   # radial wave
    n_modes = amp_x.shape[1]

    with open(os.path.join(OUT_DIR, "azimu_modes.csv"), "w") as fo:
        fo.write("time,mode,amp_x,amp_r,re_x,im_x\n")
        for it in range(n_t):
            for m in range(n_modes):
                fo.write(f"{tvals[it]:.6g},{m},{amp_x[it,m]:.8e},{amp_r[it,m]:.8e},"
                         f"{Ax_c[it,m].real:.8e},{Ax_c[it,m].imag:.8e}\n")

    # --- static-artefact floor: modes ~constant in time are sampling/geometry noise
    floor = np.nanmedian(amp_x[:5, :], axis=0)          # early-time (pre-instability) level
    print("\n== early-time axial |a_m| (t<=0.06) = artefact floor ==")
    print("  " + "  ".join(f"m{m}:{floor[m]:.1e}" for m in range(1, 9)))

    # --- envelope growth of the BENDING modes (oscillating standing waves) ---
    print("\n== axial bending-wave envelope growth (|a_m| peaks, up to saturation) ==")
    fits = {}
    for m in sorted({4, SEED_MODE, 2*SEED_MODE, 3, 5, 8}):
        if m >= n_modes:
            continue
        f = envelope_growth(tvals, amp_x[:, m])
        fits[m] = f
        gain = np.nanmax(amp_x[:, m]) / max(floor[m], 1e-30)
        tag = "SEED" if m == SEED_MODE else ("grid-C4" if m == 4 else "")
        if f:
            print(f"  m={m:2d} {tag:8s}: sigma_env={f['sigma']:+6.2f}/s  "
                  f"peak/floor={gain:5.1f}x  (env t[{f['t0']:.2f},{f['t1']:.2f}])")
        else:
            print(f"  m={m:2d} {tag:8s}: peak/floor={gain:5.1f}x  (no envelope fit)")

    make_plots(tvals, az_deg, R, X, Rbar, Xbar, amp_x, amp_r, floor, fits, n_modes)
    print(f"\nOutputs written to {OUT_DIR}/")


def make_plots(tvals, az_deg, R, X, Rbar, Xbar, amp_x, amp_r, floor, fits, n_modes):
    modes = np.arange(n_modes)
    ipk = int(np.nanargmax(amp_x[:, SEED_MODE]))        # time of strongest m=7 bending

    # (1) axial displacement dx(phi) at the m=7 peak time -> shows the 7-lobe wave
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in sorted({0, ipk//2, ipk, min(len(tvals)-1, ipk+ (len(tvals)-1-ipk)//2), len(tvals)-1}):
        ax.plot(az_deg, (X[i]-Xbar[i])*1e3, marker="o", ms=3, label=f"t={tvals[i]:.2f}")
    ax.set(xlabel="azimuth phi [deg]", ylabel="axial displacement dx(phi) [mm]",
           title=f"Bending wave dx(phi)  (m=7 peak at t={tvals[ipk]:.2f})")
    ax.set_xticks(np.arange(0, 361, 45)); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "dx_vs_phi.png"), dpi=140)

    # (2) axial mode spectrum at the m=7 peak time
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(modes[1:], amp_x[ipk, 1:]*1e3, color="tab:blue")
    for m in (4, SEED_MODE):
        if m < n_modes:
            bars[m-1].set_color("crimson" if m == SEED_MODE else "darkorange")
    ax.plot(modes[1:], floor[1:]*1e3, "k:", lw=1, label="artefact floor (t<=0.06)")
    ax.set(xlabel="azimuthal mode m", ylabel="|a_m| axial [mm]",
           title=f"Axial (bending) spectrum at t={tvals[ipk]:.2f}  (red=seed m7, orange=grid m4)")
    ax.set_xticks(np.arange(0, n_modes, 2)); ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "spectrum_axial.png"), dpi=140)

    # (3) bending-mode time histories (log) with envelope fits for m=7 and m=4
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {2:"gray", 4:"darkorange", 6:"silver", SEED_MODE:"crimson", 14:"purple"}
    for m in [2, 4, 6, SEED_MODE, 14]:
        if m < n_modes:
            ls = "-" if m in (4, SEED_MODE) else "--"
            ax.semilogy(tvals, amp_x[:, m]*1e3, ls, color=colors[m], marker=".",
                        lw=1.8 if m in (4, SEED_MODE) else 1,
                        label=f"m={m}" + (" (seed)" if m==SEED_MODE else " (grid C4)" if m==4 else " (static artefact)" if m in (2,6) else ""))
    for m, col in [(SEED_MODE, "crimson"), (4, "darkorange")]:
        f = fits.get(m)
        if f:
            tt = np.array([f["t0"], f["t1"]])
            ax.semilogy(tt, np.exp(f["intercept"]+f["sigma"]*tt)*1e3, color=col, ls=":",
                        lw=2.5, label=f"m={m} env sigma={f['sigma']:.1f}/s")
    ax.set(xlabel="time [s]", ylabel="|a_m| axial (bending) [mm]",
           title="Azimuthal bending-mode growth (seed m=7 vs grid m=4)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "mode_growth_axial.png"), dpi=140)

    # (4) mean ring geometry
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(tvals, Rbar*1e3, "b.-"); a1.set(xlabel="t [s]", ylabel="mean radius R [mm]",
            title="Ring radius (expands as it decelerates)"); a1.grid(alpha=.3)
    a2.plot(tvals, Xbar*1e3, "g.-"); a2.set(xlabel="t [s]", ylabel="mean axial X [mm]",
            title="Ring axial drift"); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "mean_ring.png"), dpi=140)
    plt.close("all")


if __name__ == "__main__":
    main()
