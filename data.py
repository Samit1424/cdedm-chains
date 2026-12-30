"""All data sets used in the likelihood.

SN (one of DES-Dovekie, Pantheon+, Union3), DESI DR2 BAO, the compressed
Planck prior of Zhai et al. (2020), ACT DR6 lensing, and the Gold-2017 RSD
compilation (fsigma8_data.md).

The supernova files are downloaded from the GitHub links below the first time they are needed,
into the folder dataset/ (or the folder set in COUPLING_DATA).
"""
import os
import urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("COUPLING_DATA", os.path.join(HERE, "dataset"))

# Each link is fixed to one commit, so the file cannot change.
_DES = "https://raw.githubusercontent.com/des-science/DES-SN5YR/c9a4fcafc4cbd19bd750dee47fc76194a45c181f/4_DISTANCES_COVMAT/"
_PAN = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/82af1443540fa9e046c317545c9b93cbbad573f8/"
        "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/")
_UN3 = "https://raw.githubusercontent.com/CobayaSampler/sn_data/61d96434cafc2770928322c38e5a750e686368ae/Union3/"
URLS = {
    "DES-SN5YR.csv": _DES + "DES-Dovekie_HD.csv",
    "STAT+SYS_DES.npz": _DES + "STAT%2BSYS.npz",
    "data.dat": _PAN + "Pantheon%2BSH0ES.dat",
    "Pantheon.cov": _PAN + "Pantheon%2BSH0ES_STAT%2BSYS.cov",
    "Union3.txt": _UN3 + "lcparam_full.txt",
    "Union3_COV.txt": _UN3 + "mag_covmat.txt",
}


def path(name):
    """Local path of a supernova file; downloads it from URLS if it is not there yet."""
    file = os.path.join(DATA_DIR, name)
    if not os.path.exists(file):
        os.makedirs(DATA_DIR, exist_ok=True)
        print("downloading", URLS[name], flush=True)
        urllib.request.urlretrieve(URLS[name], file + ".part")
        os.replace(file + ".part", file)
    return file


# ---------------- supernovae: returns z, mu, inverse covariance ----------------
def load_sn(name):
    if name == "DES":                       # DES-Dovekie
        rows = [l.split() for l in open(path("DES-SN5YR.csv")) if l.startswith("SN:")]
        flat = np.load(path("STAT+SYS_DES.npz"))
        flat = flat["cov"] if "cov" in flat else flat[flat.files[0]]
        n = int((-1 + np.sqrt(1 + 8 * flat.size)) / 2)
        cinv = np.zeros((n, n))
        cinv[np.triu_indices(n)] = flat     # the file stores the INVERSE covariance
        cinv = cinv + cinv.T - np.diag(np.diag(cinv))
        z = np.array([float(r[3]) for r in rows])[:n]
        mu = np.array([float(r[5]) for r in rows])[:n]
        return z, mu, cinv
    if name == "Pantheon":                  # Pantheon+, z >= 0.01
        d = np.genfromtxt(path("data.dat"), skip_header=1, usecols=(4, 10))
        z, mu = d[:, 0], d[:, 1]
        cov = np.loadtxt(path("Pantheon.cov"))[1:].reshape(len(z), len(z))
        m = z >= 0.01
        cov = cov[m][:, m]
        return z[m], mu[m], np.linalg.inv(cov + 1e-7 * np.eye(m.sum()))
    if name == "Union3":
        d = np.genfromtxt(path("Union3.txt"), skip_header=1, usecols=(1, 4))
        z, mu = d[:, 0], d[:, 1]
        cov = np.loadtxt(path("Union3_COV.txt"))[1:].reshape(len(z), len(z))
        return z, mu, np.linalg.inv(cov + 1e-7 * np.eye(len(z)))
    raise ValueError(name)


# ---------------- DESI DR2 BAO: DV/rd(0.295), DM/rd x6, DH/rd x6 ----------------
# Values, errors and DM-DH correlations as printed in the DESI papers: arXiv:2503.14738 (galaxies and
# quasars) and arXiv:2503.14739 (Lyman alpha, z = 2.33).  The files with more digits, which are not used here:
# https://github.com/CobayaSampler/bao_data/tree/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2
Z_BAO_DV, Z_BAO_DMDH = np.array([0.295]), np.array([0.51, 0.706, 0.934, 1.321, 1.484, 2.33])
BAO_OBS = np.array([7.942,
                    13.588, 17.351, 21.576, 27.601, 30.512, 38.988,
                    21.863, 19.455, 17.641, 14.176, 12.817, 8.632])
_err = np.array([0.075,
                 0.167, 0.177, 0.152, 0.318, 0.76, 0.531,
                 0.425, 0.33, 0.193, 0.221, 0.516, 0.101])
_corr = np.eye(13)
for _i, _r in enumerate([-0.459, -0.416, -0.414, -0.434, -0.415, -0.477]):
    _corr[1 + _i, 7 + _i] = _corr[7 + _i, 1 + _i] = _r
BAO_ICOV = np.linalg.inv(_corr * np.outer(_err, _err))

# ---------------- compressed CMB: (R, l_A, omega_b, omega_c, N_eff) ----------------
# Zhai, Park, Wang & Ratra, JCAP 07 (2020) 009, eq. (16)
CMB_MEAN = np.array([1.7661, 301.7293, 0.02191, 0.1194, 2.8979])
CMB_ICOV = np.array([
    [ 2.0432792738e+04, -1.6040520147e+02,  2.4206401443e+05, -1.0870078590e+05,  1.8449444080e+03],
    [-1.6040520147e+02,  7.2626831547e+01,  1.0526374020e+04, -3.5778570904e+02, -5.0662662765e+01],
    [ 2.4206401443e+05,  1.0526374020e+04,  3.1785025453e+07,  5.0125547274e+05, -3.2512273061e+04],
    [-1.0870078590e+05, -3.5778570904e+02,  5.0125547274e+05,  9.7492989144e+05, -1.5441599742e+04],
    [ 1.8449444080e+03, -5.0662662765e+01, -3.2512273061e+04, -1.5441599742e+04,  3.1491984930e+02]])

# ---------------- ACT DR6 lensing: sigma8 Om^0.25 = 0.818 (0.3)^0.25 ----------------
LENS_OBS, LENS_ERR = 0.6054, 0.0163

# ---------------- RSD: Gold-2017 (Nesseris et al. 2017, Table III) ----------------
GOLD = [("2MASS", .02, .314, .048), ("SnIa+IRAS", .02, .398, .065), ("6dFGS+SnIa", .02, .428, .0465),
        ("SDSS-veloc", .10, .370, .130), ("SDSS-MGS", .15, .490, .145), ("2dFGRS", .17, .510, .060),
        ("GAMA", .18, .360, .090), ("GAMA", .38, .440, .060), ("SDSS-LRG-200", .25, .3512, .0583),
        ("SDSS-LRG-200", .37, .4602, .0378), ("BOSS-LOWZ", .32, .384, .095), ("SDSS-CMASS", .59, .488, .060),
        ("WiggleZ", .44, .413, .080), ("WiggleZ", .60, .390, .063), ("WiggleZ", .73, .437, .072),
        ("VIPERS PDR-2", .60, .550, .120), ("VIPERS PDR-2", .86, .400, .110), ("FastSound", 1.40, .482, .116)]
WIGGLEZ_COV = 1e-3 * np.array([[6.400, 2.570, 0.000], [2.570, 3.969, 2.540], [0.000, 2.540, 5.184]])


def load_rsd():
    """z, f sigma8, inverse covariance, fiducial Om and H0 of each point (for the AP factor)."""
    lines = open(os.path.join(HERE, "fsigma8_data.md"), encoding="utf-8").read().split("## Points used")[0].splitlines()
    raw = np.array([l.strip("| ").split("|") for l in lines if l.startswith("| ") and l[2].isdigit()], float)
    used, rows = set(), []
    for lab, zt, ft, et in GOLD:            # each Gold point is matched to its row in the table
        i = next(i for i in range(len(raw)) if i not in used and abs(raw[i, 1] - zt) < 2e-3
                 and abs(raw[i, 2] - ft) < 2e-3 and abs(raw[i, 3] - et) < 2e-3)
        used.add(i)
        om = 0.25 if lab == "SDSS-LRG-200" else raw[i, 4]   # fiducial of the original paper
        rows.append((lab, raw[i, 1], raw[i, 2], raw[i, 3], om, raw[i, 5]))
    lab = [r[0] for r in rows]
    z, f, e, om, h0 = (np.array([r[k] for r in rows]) for k in range(1, 6))
    cov = np.diag(e**2)
    w = [i for i, l in enumerate(lab) if l == "WiggleZ"]
    cov[np.ix_(w, w)] = WIGGLEZ_COV
    return z, f, np.linalg.inv(cov), om, h0
