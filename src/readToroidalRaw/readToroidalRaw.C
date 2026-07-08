#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "IFstream.H"
#include "List.H"
#include "Field.H"
#include "vector.H"
#include "stringOps.H"
#include "IStringStream.H"
#include <cmath>

#include <algorithm> // for lower_bound

using namespace Foam;

// ---------------- Parsing .raw file data, preparing for interp --------------------//

// skip blank lines and lines starting with '#'
static bool readNextDataLine(IFstream& is, string& line)
{
    while (true)
    {
        if (!is.good()) return false;
        is.getLine(line);
        line = stringOps::trim(line);
        if (line.empty()) continue;
        if (line[0] == '#') continue;
        return true;
    }
}

static List<scalar> readAxisRaw(const fileName& fpath, label& nOut)
{
    Info<< "Reading axis: " << fpath << nl;
    IFstream is(fpath);
    if (!is.good())
        FatalErrorInFunction << "Cannot open " << fpath << exit(FatalError);

    string line;
    if (!readNextDataLine(is, line))
        FatalErrorInFunction << "Empty axis file: " << fpath << exit(FatalError);

    nOut = readLabel(IStringStream(line)());

    List<scalar> vals(nOut);
    label i = 0;
    while (i < nOut && readNextDataLine(is, line))
    {
        vals[i++] = readScalar(IStringStream(line)());
    }
    if (i != nOut)
        FatalErrorInFunction
            << "Expected " << nOut << " values in " << fpath
            << " but got " << i << exit(FatalError);

    return vals;
}

// linear index helper with phi fastest
inline label idx(label iX, label iY, label iP, label Nx, label Ny, label Nphi)
{
    return ((iX*Ny) + iY)*Nphi + iP;
}

static Field<vector> readUraw(const fileName& fpath, label& Nx, label& Ny, label& Nphi)
{
    Info<< "Reading U field: " << fpath << nl;
    IFstream is(fpath);
    if (!is.good())
        FatalErrorInFunction << "Cannot open " << fpath << exit(FatalError);

    string line;

    // header: "Nx Ny Nphi"
    if (!readNextDataLine(is, line))
        FatalErrorInFunction << "Empty U file: " << fpath << exit(FatalError);

    {
        IStringStream hdr(line);
        Nx = readLabel(hdr);
        Ny = readLabel(hdr);
        Nphi = readLabel(hdr);
    }

    // optional order/comment line
    (void)readNextDataLine(is, line); // best effort; tolerates if not present (will be first data line)

    Field<vector> U(Nx*Ny*Nphi, vector::zero);
    label nRead = 0;

    auto parseTriple = [](const string& s)->vector
    {
        IStringStream iss(s);
        scalar ux = readScalar(iss);
        scalar uy = readScalar(iss);
        scalar uz = readScalar(iss);
        return vector(ux, uy, uz);
    };

    // We already consumed one non-comment line into 'line'.
    // It might be data or a comment; if it starts with '#', drop it.
    if (!line.empty() && line[0] != '#')
    {
        U[nRead++] = parseTriple(line);
    }

    while (readNextDataLine(is, line))
    {
        if (line[0] == '#') continue;
        if (!is.good()) break;
        U[nRead++] = parseTriple(line);
    }

    if (nRead != Nx*Ny*Nphi)
        FatalErrorInFunction
            << "U.raw count mismatch. Header: Nx*Ny*Nphi = "
            << Nx << "*" << Ny << "*" << Nphi << " = " << (Nx*Ny*Nphi)
            << ", but read " << nRead << exit(FatalError);

    return U;
}


// ---------------------- index locator on non-uniform axis ----------------------//
// returns lower index i0 such that axis[i0] <= q < axis[i0+1]
// clamps to [0, axis.size()-2] if q is out of range; returns also the weight t in [0, 1]
static inline void bracketAndWeight
(
    const List<scalar>& axis,
    const scalar q,
    label& i0,
    scalar& t
)
{
    const label N = axis.size();
    if (N < 2) FatalErrorInFunction << "Axis length < 2" << exit(FatalError);

    if (q <= axis[0])
    {
        i0 = 0;
        const scalar denom = axis[1] - axis[0];
        t = denom > SMALL ? (q - axis[0]) / denom : 0.0; // may be negative if q<min
        t = max(0.0, min(1.0, t));
        return;
    }
    if (q >= axis[N-1])
    {
        i0 = N-2;
        const scalar denom = axis[N-1] - axis[N-2];
        t = denom > SMALL ? (q - axis[N-2]) / denom : 0.0; // may be >1 if q>max
        t = max(0.0, min(1.0, t));
        return;
    }

    // interior: binary search
    // find first element >= q
    auto it = std::lower_bound(axis.begin(), axis.end(), q);
    label i1 = it - axis.begin();
    i0 = i1 - 1;
    const scalar a0 = axis[i0], a1 = axis[i1];
    const scalar denom = a1 - a0;
    t = denom > SMALL ? (q - a0) / denom : 0.0;
    t = max(0.0, min(1.0, t));
}

// ---------- new: trilinear interpolation (phi fastest storage) ----------

static inline vector trilinearSample
(
    const List<scalar>& X,
    const List<scalar>& Y,
    const List<scalar>& PHI,
    const Field<vector>& U,
    const label Nx,
    const label Ny,
    const label Nphi,
    const scalar Xq,
    const scalar Yq,
    scalar PHIq   // radians, assumed within [PHI[0], PHI[Nphi-1]]
)
{
    // If you later store phi in [0, 2π), uncomment wrap:
    // const scalar phiMin = PHI[0], phiMax = PHI[Nphi-1];
    // const scalar period = 2.0*M_PI;
    // while (PHIq < phiMin)  PHIq += period;
    // while (PHIq >= phiMax) PHIq -= period;

    label ix0; scalar tx;
    bracketAndWeight(X, Xq, ix0, tx);
    label iy0; scalar ty;
    bracketAndWeight(Y, Yq, iy0, ty);
    label ip0; scalar tp;
    bracketAndWeight(PHI, PHIq, ip0, tp);

    const label ix1 = min(ix0 + 1, Nx - 1);
    const label iy1 = min(iy0 + 1, Ny - 1);
    const label ip1 = min(ip0 + 1, Nphi - 1); // if periodic in phi, wrap to 0 here

    // Fetch 8 corner vectors
    const vector V000 = U[idx(ix0, iy0, ip0, Nx, Ny, Nphi)];
    const vector V001 = U[idx(ix0, iy0, ip1, Nx, Ny, Nphi)];
    const vector V010 = U[idx(ix0, iy1, ip0, Nx, Ny, Nphi)];
    const vector V011 = U[idx(ix0, iy1, ip1, Nx, Ny, Nphi)];
    const vector V100 = U[idx(ix1, iy0, ip0, Nx, Ny, Nphi)];
    const vector V101 = U[idx(ix1, iy0, ip1, Nx, Ny, Nphi)];
    const vector V110 = U[idx(ix1, iy1, ip0, Nx, Ny, Nphi)];
    const vector V111 = U[idx(ix1, iy1, ip1, Nx, Ny, Nphi)];

    // Interpolate along phi (tp), then Y (ty), then X (tx)
    const vector V00 = V000*(1.0 - tp) + V001*tp;
    const vector V01 = V010*(1.0 - tp) + V011*tp;
    const vector V10 = V100*(1.0 - tp) + V101*tp;
    const vector V11 = V110*(1.0 - tp) + V111*tp;

    const vector V0 = V00*(1.0 - ty) + V01*ty;
    const vector V1 = V10*(1.0 - ty) + V11*ty;

    return V0*(1.0 - tx) + V1*tx;
}


template<class T>
static Pair<scalar> minMax(const T& fld)
{
    scalar mn = GREAT;
    scalar mx = -GREAT;
    forAll(fld, i)
    {
        mn = min(mn, fld[i]);
        mx = max(mx, fld[i]);
    }
    return Pair<scalar>(mn, mx);
}

int main(int argc, char *argv[])
{
    argList::addOption("X", "path", "Path to X.raw (default: ./initialU_data/X.raw)");
    argList::addOption("Y", "path", "Path to Y.raw (default: ./initialU_data/Y.raw)");
    argList::addOption("phi", "path", "Path to phi.raw (default: ./initialU_data/phi.raw)");
    argList::addOption("U", "path", "Path to U.raw (default: ./initialU_data/U.raw)");
    argList::addBoolOption
    (
        "perturb",
        "enable azimuthal radial perturbation of the ring (default: off)"
    );
    argList::addOption("m", "int", "azimuthal mode number to seed (default: 7)");
    argList::addOption("eps", "scalar", "radial perturbation amplitude in metres (default: 0.01*0.02 = 2e-4)");
    argList::addOption("phaseDeg", "scalar", "azimuthal phase shift in degrees (default: 7.5)");

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    // mesh not strictly needed for reading, but we'll usually run inside a case
    // #include "createMesh.H"

    const word xPath = args.optionFound("X") ? args["X"] : "X.raw";
    const word yPath = args.optionFound("Y") ? args["Y"] : "Y.raw";
    const word pPath = args.optionFound("phi") ? args["phi"] : "phi.raw";
    const word uPath = args.optionFound("U") ? args["U"] : "U.raw";
    const bool perturb = args.optionFound("perturb");
    Info<< "Radial perturbation: " << (perturb ? "ON" : "OFF") << nl;


    // Perturbation parameters (CLI-overridable; defaults preserve legacy behaviour).
    // The fold-fixed seed is clean for ANY m (odd or even) — see the forAll loop below.
    const scalar eps = args.optionFound("eps") ? args.optionRead<scalar>("eps") : 0.01 * 0.02;
    const label  m   = args.optionFound("m")   ? args.optionRead<label>("m")    : 7;
    const scalar phaseDeg = args.optionFound("phaseDeg") ? args.optionRead<scalar>("phaseDeg") : 7.5;
    const scalar phaseShift = phaseDeg * M_PI / 180.0;
    if (perturb)
        Info<< "Seeding mode m=" << m << ", eps=" << eps
            << " m, phase=" << phaseDeg << " deg" << nl;

    // Read axes
    label NxA=0, NyA=0, NpA=0;
    List<scalar> X = readAxisRaw(xPath, NxA);
    List<scalar> Y = readAxisRaw(yPath, NyA);
    List<scalar> PHI = readAxisRaw(pPath, NpA);

    // Read U
    label Nx=0, Ny=0, Nphi=0;
    Field<vector> Uraw = readUraw(uPath, Nx, Ny, Nphi);

    // Sanity: dims must match
    if (Nx != NxA || Ny != NyA || Nphi != NpA)
    {
        FatalErrorInFunction
            << "Dimension mismatch between axes and U header:"
            << " X:" << NxA << " Y:" << NyA << " phi:" << NpA
            << " vs U:" << Nx << "," << Ny << "," << Nphi << exit(FatalError);
    }

    // ------------------------------ Just for reporting Parse results, ignore ---------------------------------------------------- //
    // Report ranges
    Pair<scalar> Xmm = minMax(X);
    Pair<scalar> Ymm = minMax(Y);
    Pair<scalar> Pmm = minMax(PHI);

    // Compute simple stats for Ux only (others similar)
    scalar uxMin = GREAT, uxMax = -GREAT;
    scalar uyMin = GREAT, uyMax = -GREAT;
    scalar uzMin = GREAT, uzMax = -GREAT;

    forAll(Uraw, i)
    {
        const vector& v = Uraw[i];
        uxMin = min(uxMin, v.x());
        uxMax = max(uxMax, v.x());
        uyMin = min(uyMin, v.y());
        uyMax = max(uyMax, v.y());
        uzMin = min(uzMin, v.z());
        uzMax = max(uzMax, v.z());
    }

    Info<< "\nRead summary:\n"
        << "  Nx=" << Nx << "  Ny=" << Ny << "  Nphi=" << Nphi << nl
        << "  X range  : [" << Xmm.first() << ", " << Xmm.second() << "]\n"
        << "  Y range  : [" << Ymm.first() << ", " << Ymm.second() << "]\n"
        << "  phi range: [" << Pmm.first() << ", " << Pmm.second() << "]\n"
        << "  Ux range : [" << uxMin << ", " << uxMax << "]\n"
        << "  Uy range : [" << uyMin << ", " << uyMax << "]\n"
        << "  Uz range : [" << uzMin << ", " << uzMax << "]\n" << endl;

    Info<< "OK: raw files parsed. (Next step: interpolate onto mesh and write 0/U.)" << nl;

    // ------------------------------ Just for reporting Parse results, ignore ---------------------------------------------------- //

    // 3) Prepare output volVectorField Uof
    volVectorField U
    (
        IOobject
        (
            "U",
            // runTime.timeName(),
            Time::timeName(runTime.time().value(), 6),
            mesh,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh
        // dimensionedVector("U", dimensionSet(0,1,-1,0,0,0,0), vector::zero)  // Initializing U to zero
    );


    // 4) Map each cell centre (x,y,z) -> (X,Y,phi) and sample
    const vectorField& cellCentres = mesh.C().primitiveField();
    label nClampedX = 0, nClampedY = 0, nClampedPhiBelow = 0, nClampedPhiAbove = 0;

    const scalar phiMin = PHI[0];
    const scalar phiMax = PHI[Nphi-1];
    // If later using 0..2π periodic, set period and wrap instead of clamp:
    // const scalar period = 2.0*M_PI;

    forAll(cellCentres, i)
    {
        const point& c = cellCentres[i];

        const scalar Xq = c.x();
        scalar Yq = ::sqrt(sqr(c.y()) + sqr(c.z())) * std::copysign(1.0, c.z());
        const scalar phiTrue = ::atan2(c.z(), c.y());   // UNFOLDED azimuth, range (-π, π]
        scalar PHIq = phiTrue;
        if (PHIq < 0.0) PHIq += M_PI;                   // fold to [0,π] for base-field lookup ONLY

        // optional radial perturbation (off by default; -perturb to enable)
        // Perturb the radial MAGNITUDE using the UNFOLDED azimuth so the seed is a
        // clean single mode for ANY m (odd OR even). The old code perturbed the signed
        // Yq with the folded PHIq, which introduced a hemisphere sign flip that only
        // cancelled for odd m; even m got shredded into sidebands. Odd-m behaviour is
        // unchanged (still dr = -eps*cos(m*phi+phase)); even m is now clean too.
        if (perturb)
        {
            const scalar deltaR = eps * std::cos(m * phiTrue + phaseShift);
            const scalar rMag   = std::fabs(Yq) + deltaR;   // perturb magnitude
            Yq = rMag * std::copysign(1.0, c.z());          // restore hemisphere sign
        }

        // Map to [0, π] storage if needed:
        // for half-ring storage: shift negative to [0, π] by reflection or clamp.
        // // Here we clamp to [phiMin, phiMax].
        // if (PHIq < phiMin) { PHIq = phiMin; ++nClampedPhiBelow; }
        // if (PHIq > phiMax) { PHIq = phiMax; ++nClampedPhiAbove; }

        // // (Optional) clamp X,Y to axis range (extrapolation becomes nearest)
        const scalar Xqc = min(max(Xq, X[0]), X[Nx-1]);
        const scalar Yqc = min(max(Yq, Y[0]), Y[Ny-1]);
        // if (Xqc != Xq) ++nClampedX;
        // if (Yqc != Yq) ++nClampedY;

        // ring strength now lives solely in Omega (set in the IC generator); no hidden 0.5 scaling
        U[i] = trilinearSample(X, Y, PHI, Uraw, Nx, Ny, Nphi, Xqc, Yqc, PHIq);
    }

    // U.correctBoundaryConditions();
    U.write();

    Info<< "Wrote 0/U\n"
        << "Clamped queries: X=" << nClampedX
        << " Y=" << nClampedY
        << " phiBelow=" << nClampedPhiBelow
        << " phiAbove=" << nClampedPhiAbove << nl;

    Info<< "Done." << nl;


    return 0;
}
