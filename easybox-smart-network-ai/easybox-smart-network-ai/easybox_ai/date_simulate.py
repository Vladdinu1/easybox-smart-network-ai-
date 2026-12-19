"""
MODULUL 0 – Datele (simulate) ale zonei pilot.

De ce simulăm? Datele reale (colete pe zonă, ocuparea fiecărui easybox) sunt
confidențiale. Generăm date realiste, calibrate pe cifre publice despre Sameday,
cu o sămânță fixă: oricine rulează codul obține exact aceleași rezultate.
"""

from dataclasses import dataclass

import numpy as np

from . import config as cfg


@dataclass
class ZonaPilot:
    P: np.ndarray            # (n, 2) coordonatele micro-zonelor, în km
    gospodarii: np.ndarray   # (n,) numărul de gospodării din fiecare micro-zonă
    online: np.ndarray       # (n,) rata de cumpărători online
    cartier: np.ndarray      # (n,) indicele cartierului
    nume_cartiere: list
    efect_local: np.ndarray  # (n,) preferințe locale pe care modelul NU le vede


@dataclass
class Retea:
    pozitii: np.ndarray      # (m, 2) coordonatele easybox-urilor, în km
    sertare: np.ndarray      # (m,) capacitatea (număr de sertare)
    nume: str = "Azi"
    nr_noi: int = 0          # câte easybox-uri sunt noi (ultimele din listă)


def genereaza_zona():
    """Micro-zonele (grupuri de blocuri, ~210 gospodării fiecare) ale celor 11 cartiere din zona pilot."""
    rng = np.random.default_rng(cfg.SEED)
    P, gosp, online, cartier = [], [], [], []
    for idx, (_, cx, cy, sigma, n, rata) in enumerate(cfg.CARTIERE):
        abatere = rng.normal(0, sigma, (n, 2))
        raza = np.linalg.norm(abatere, axis=1, keepdims=True)
        abatere *= np.minimum(1, 2 * sigma / raza)          # fără puncte izolate: cel mult 2σ de centru
        P.append(np.array([cx, cy]) + abatere)
        g = rng.lognormal(np.log(cfg.GOSPODARII_MEDIAN), cfg.GOSPODARII_SIGMA_LOG, n)
        gosp.append(np.clip(g, cfg.GOSPODARII_MIN, cfg.GOSPODARII_MAX).round())
        online.append(np.clip(rng.normal(rata, 0.05, n), 0.25, 0.85))
        cartier.append(np.full(n, idx))
    n_total = sum(len(g) for g in gosp)
    return ZonaPilot(
        P=np.vstack(P),
        gospodarii=np.concatenate(gosp),
        online=np.concatenate(online),
        cartier=np.concatenate(cartier),
        nume_cartiere=[c[0] for c in cfg.CARTIERE],
        efect_local=rng.normal(0, cfg.ZGOMOT_ZONA, n_total),
    )


def genereaza_retea_existenta(zona):
    """
    Easybox-urile de azi:
      * LOCUL: unde există parteneri (20% în jurul marilor puncte comerciale, 80% în cartiere),
        nu după un calcul de acoperire;
      * MĂRIMEA: după cererea dintr-o zi OBIȘNUITĂ din 2026, cu o rezervă (~2,2×) și
        variații date de spațiul disponibil. Vârful de Black Friday nu e luat în calcul.
    """
    rng = np.random.default_rng(cfg.SEED + 1)
    m = cfg.NR_EASYBOX_EXISTENTE
    n_hub = int(round(m * cfg.PONDERE_LANGA_HUBURI))
    huburi = np.array(cfg.HUBURI_COMERCIALE)
    abatere = rng.normal(0, cfg.SIGMA_HUB_KM, (n_hub, 2))
    abatere *= np.minimum(1, cfg.SIGMA_HUB_KM / np.linalg.norm(abatere, axis=1, keepdims=True))  # max. 1 km
    langa_huburi = huburi[rng.integers(0, len(huburi), n_hub)] + abatere
    p = zona.gospodarii / zona.gospodarii.sum()
    idx = rng.choice(len(p), m - n_hub, replace=False, p=p)
    rezidentiale = zona.P[idx] + rng.normal(0, 0.12, (m - n_hub, 2))
    pozitii = np.vstack([langa_huburi, rezidentiale])

    zi_obisnuita = variabile_timp(np.array([np.datetime64(cfg.ZI_DIMENSIONARE_ISTORICA, "D")]))
    colete = np.exp(matrice_X(zona, zi_obisnuita) @ cfg.beta_adevarat() + zona.efect_local)
    asign = ((zona.P[:, None, :] - pozitii[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    ocupare_obisnuita = np.bincount(asign, weights=colete, minlength=m) * cfg.TIMP_PASTRARE_ZILE
    sertare = cfg.REZERVA_ISTORICA * ocupare_obisnuita * rng.lognormal(0, cfg.ZGOMOT_MARIME, m)
    sertare = np.clip(np.round(sertare / 10) * 10, 40, cfg.SERTARE_MAX).astype(int)
    return Retea(pozitii, sertare)


# ---------------------------------------------------------------------------
# Calendarul și variabilele de timp
# ---------------------------------------------------------------------------
def zile_intre(start, end):
    return np.arange(np.datetime64(start, "D"), np.datetime64(end, "D") + np.timedelta64(1, "D"))


def variabile_timp(zile):
    """Variabilele de calendar folosite de model: weekend, vară, Black Friday, decembrie, trend."""
    zile = zile.astype("datetime64[D]")
    zi_sapt = (zile.astype("int64") + 3) % 7                      # 0 = luni, ..., 6 = duminică
    inceput_luna = zile.astype("datetime64[M]").astype("datetime64[D]")
    luna = zile.astype("datetime64[M]").astype("int64") % 12 + 1
    zi_luna = (zile - inceput_luna).astype("int64") + 1
    black_friday = np.zeros(len(zile))
    for data in cfg.BLACK_FRIDAY.values():
        d0 = np.datetime64(data, "D")
        black_friday += ((zile >= d0) & (zile < d0 + cfg.ZILE_CAMPANIE_BF)).astype(float)
    return {
        "weekend": (zi_sapt >= 5).astype(float),
        "vara": np.isin(luna, [7, 8]).astype(float),
        "black_friday": black_friday,
        "decembrie": ((luna == 12) & (zi_luna <= 20)).astype(float),
        "trend": (zile - np.datetime64(cfg.DATA_START, "D")).astype("int64") / 365.25,
        "zi_sapt": zi_sapt,
    }


NUME_VARIABILE = ["termen liber", "ln(gospodării)", "rată online", "weekend", "vară (iul.–aug.)",
                  "campanie Black Friday", "decembrie (1–20)", "trend (ani)"]


def matrice_X(zona, timp):
    """
    Matricea de date X (o linie = o micro-zonă într-o zi), ordonată zi cu zi:
    primele n linii = ziua 1 pentru toate micro-zonele, următoarele n = ziua 2 etc.
    """
    T, n = len(timp["trend"]), len(zona.gospodarii)
    X = np.empty((T * n, len(NUME_VARIABILE)))
    X[:, 0] = 1.0
    X[:, 1] = np.tile(np.log(zona.gospodarii), T)
    X[:, 2] = np.tile(zona.online, T)
    for j, cheie in enumerate(["weekend", "vara", "black_friday", "decembrie", "trend"], start=3):
        X[:, j] = np.repeat(timp[cheie], n)
    return X


def simuleaza_istoric(zona):
    """Coletele livrate zilnic în fiecare micro-zonă, ian. 2025 – nov. 2026."""
    rng = np.random.default_rng(cfg.SEED + 2)
    zile = zile_intre(cfg.DATA_START, cfg.DATA_END)
    timp = variabile_timp(zile)
    X = matrice_X(zona, timp)
    T, n = len(zile), len(zona.gospodarii)
    log_lambda = X @ cfg.beta_adevarat() + np.tile(zona.efect_local, T) + rng.normal(0, cfg.ZGOMOT_ZI, T * n)
    colete = rng.poisson(np.exp(log_lambda)).reshape(T, n)
    return zile, timp, X, colete
