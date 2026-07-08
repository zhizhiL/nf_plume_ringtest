#!/usr/bin/env python3
"""Convergence analysis: growth rate of the seeded m=6 (and grid m=4) for one case.
Usage: python3 conv_analyze.py <case_dir>
Reads <case>/postProcessing/maxQOnPlanes/<t>/plane_*, builds r(phi,t) & x(phi,t) via
the Q>0 centroid, forms complex azimuthal modes, and reports for m in {4,6,8}:
  - combined displacement envelope sqrt(|aR|^2+|aX|^2)  [grid-independent 'total' amplitude]
  - growth rate sigma from ln(envelope) linear fit over the rising window
  - whether it grows STEADILY (envelope monotone, omega~0 = Widnall) or OSCILLATES (stable)
"""
import sys, os, glob, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CASE = sys.argv[1].rstrip("/")
PP   = os.path.join(CASE, "postProcessing", "maxQOnPlanes")
TAG  = os.path.basename(CASE)
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 6

def paz(f):
    m=re.search(r"plane_([0-9p]+)",os.path.basename(f)); return float(m.group(1).replace("p",".")) if m else None

def times():
    out=[]
    for d in os.listdir(PP):
        try: out.append((float(d),d))
        except: pass
    return sorted(out)

def grid():
    t0=times()[0][1]; azs=set()
    for f in glob.glob(os.path.join(PP,t0,"plane_*")):
        a=paz(f)
        if a is not None: azs.add(round(a%360,4)); azs.add(round((a+180)%360,4))
    return np.array(sorted(azs))

AZ=grid(); NAZ=len(AZ); IDX={a:j for j,a in enumerate(AZ)}

def extract():
    ts=times(); tv=np.array([t for t,_ in ts])
    R=np.full((len(ts),NAZ),np.nan); X=np.full((len(ts),NAZ),np.nan)
    for it,(t,d) in enumerate(ts):
        for f in glob.glob(os.path.join(PP,d,"plane_*")):
            b=paz(f)
            if b is None: continue
            a=pd.read_csv(f,sep=r"\s+",comment="#",header=None,usecols=range(4),dtype=float).to_numpy()
            P=a[:,0:3];Q=a[:,3];ab=np.deg2rad(b);s=P[:,1]*np.cos(ab)+P[:,2]*np.sin(ab)
            for sgn,phi in ((+1,round(b%360,4)),(-1,round((b+180)%360,4))):
                sel=((sgn*s)>0)&(Q>0)
                if sel.sum()<5: continue
                w=Q[sel];c=(w[:,None]*P[sel]).sum(0)/w.sum()
                j=IDX.get(phi,int(np.argmin(np.abs(AZ-phi))))
                R[it,j]=np.hypot(c[1],c[2])*1e3; X[it,j]=c[0]*1e3
    return tv,R,X

def cmodes(F):
    F=F-np.nanmean(F,axis=1,keepdims=True); A=np.fft.rfft(np.nan_to_num(F),axis=1)/NAZ; A[:,1:]*=2; return A

def growth(tv, env):
    """Fit ln(env) over the rising window (from 2nd point up to the max)."""
    y=np.asarray(env); good=np.isfinite(y)&(y>0); t=tv[good]; y=y[good]
    imax=int(np.argmax(y))
    w=(np.arange(len(y))>=1)&(np.arange(len(y))<=imax)
    if w.sum()<3: return None
    sig,b=np.polyfit(t[w],np.log(y[w]),1)
    yhat=b+sig*t[w]; r2=1-np.var(np.log(y[w])-yhat)/max(np.var(np.log(y[w])),1e-30)
    return dict(sigma=sig,intercept=b,t0=t[w][0],t1=t[w][-1],r2=r2,imax=imax,tmax=t[imax])

def main():
    tv,R,X=extract()
    AR=cmodes(R); AX=cmodes(X)
    Rbar=np.nanmean(R,axis=1)
    print(f"\n===== {TAG} =====  {len(tv)} times t=[{tv[0]:.3f},{tv[-1]:.3f}], {NAZ} az, R0={np.nanmean(Rbar):.2f}mm")
    print(f"{'mode':>4} {'a0(mm)':>7} {'peak(mm)':>8} {'gain':>5} {'sigma/s':>8} {'r2':>5}  behaviour")
    fig,ax=plt.subplots(figsize=(9,5.5))
    res={}
    for m,col in [(4,"darkorange"),(SEED,"crimson"),(8,"gray")]:
        if m>=AR.shape[1]: continue
        aR=np.abs(AR[:,m]); aX=np.abs(AX[:,m]); env=np.hypot(aR,aX)
        g=growth(tv,env); res[m]=(env,g)
        a0=np.median(env[:2]); pk=env[g["imax"]] if g else np.nanmax(env); gain=pk/max(a0,1e-9)
        # steady (monotone rise -> omega~0) vs oscillatory: count interior dips below 0.7*running max
        dips=sum(1 for i in range(1,len(env)-1) if env[i]<env[i-1] and env[i]<env[i+1] and env[i]<0.7*np.max(env[:i+2]))
        beh = "STEADY grow (omega~0)" if (g and g["sigma"]>0 and dips<=1 and gain>2) else \
              ("oscillates (stable)" if dips>=2 else "flat/neutral")
        sig = g["sigma"] if g else float('nan'); r2=g["r2"] if g else 0
        tag = " <-SEED" if m==SEED else (" <-grid" if m==4 else "")
        print(f"m={m:2d} {a0:7.3f} {pk:8.3f} {gain:5.1f} {sig:+8.2f} {r2:5.2f}  {beh}{tag}")
        ax.semilogy(tv,env,marker=".",color=col,label=f"m={m} env (sig={sig:+.1f}/s)")
        ax.semilogy(tv,aR,":",color=col,alpha=.4); ax.semilogy(tv,aX,"--",color=col,alpha=.4)
    ax.set(xlabel="t [s]",ylabel="|a_m| combined (solid), radial(:) axial(--) [mm]",
           title=f"{TAG}: seeded m={SEED} vs grid m=4 growth")
    ax.legend(); ax.grid(alpha=.3,which="both")
    out=os.path.join(CASE,f"conv_growth_{TAG}.png"); fig.tight_layout(); fig.savefig(out,dpi=140)
    print(f"saved {out}")

if __name__=="__main__":
    main()
