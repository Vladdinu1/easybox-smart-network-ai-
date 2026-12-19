"""
Scenariile comparate, la ACELAȘI buget (k easybox-uri noi × 80 de sertare):

  A. Azi                – rețeaua existentă, fără schimbări;
  B. Extindere clasică  – de fiecare dată, lângă easybox-ul cel mai aglomerat se montează încă
                          un locker de 80 de sertare, în aceeași locație;
  C. Extindere cu AI    – locațiile noi vin din K-means (modulul 2), iar sertarele (cele k × 80
                          noi, plus modulele mutate de la easybox-urile subutilizate) sunt
                          împărțite cu regula Lagrange (modulul 3).
"""

import numpy as np

from . import config as cfg
from .amplasare import dist2, kmeans_cu_centre_fixe, minute_de_mers
from .capacitate import aloca_lagrange, erlang_b, rotunjeste_la_module
from .date_simulate import Retea


def asignare(zona, retea):
    """Fiecare micro-zonă alege cel mai apropiat easybox."""
    return dist2(zona.P, retea.pozitii).argmin(axis=1)


def evalueaza(zona, retea, colete_zona):
    """Indicatorii unei rețele într-o zi cu cererea dată (colete pe micro-zonă)."""
    m = len(retea.pozitii)
    lam = np.bincount(asignare(zona, retea), weights=colete_zona, minlength=m)  # colete/zi pe easybox
    a = lam * cfg.TIMP_PASTRARE_ZILE                                            # legea lui Little
    p_plin = erlang_b(retea.sertare, a)
    redirectionate = lam * p_plin
    minute = minute_de_mers(zona.P, retea.pozitii)
    g = zona.gospodarii
    return {
        "colete": lam, "ocupare": a, "p_plin": p_plin, "minute": minute,
        "redirectionate": redirectionate.sum(),
        "pct_redirectionate": redirectionate.sum() / lam.sum(),
        "grad_ocupare": a.sum() / retea.sertare.sum(),
        "easybox_critice": int((p_plin > 0.05).sum()),
        "minute_medii": float(np.average(minute, weights=g)),
        "pct_departe": float(g[minute > cfg.PRAG_MINUTE].sum() / g.sum()),
    }


def redirectionari_pe_an(zona, retea, colete_zi_zona):
    """Coletele redirecționate în fiecare zi a anului (colete_zi_zona: matrice zile × micro-zone)."""
    m = len(retea.pozitii)
    A = np.zeros((len(zona.P), m))
    A[np.arange(len(zona.P)), asignare(zona, retea)] = 1.0
    lam = colete_zi_zona @ A                                   # zile × easybox-uri
    p_plin = erlang_b(retea.sertare[None, :], lam * cfg.TIMP_PASTRARE_ZILE)
    return (lam * p_plin).sum(axis=1)


def extindere_clasica(zona, retea0, colete_varf, k, rng=None):
    """
    Metoda reactivă („unde e plin, mai punem unul”): de k ori, lângă easybox-ul cu cel mai mare
    grad de ocupare se montează încă un locker de 80 de sertare, în aceeași locație.
    Clienții rămân la aceeași distanță; crește doar capacitatea locului respectiv.
    """
    sert = retea0.sertare.copy()
    lam = np.bincount(asignare(zona, retea0), weights=colete_varf, minlength=len(sert))
    for _ in range(k):
        j = np.argmax(lam * cfg.TIMP_PASTRARE_ZILE / sert)        # cel mai aglomerat easybox
        sert[j] += cfg.SERTARE_PER_EASYBOX_NOU
    return Retea(retea0.pozitii.copy(), sert, "Extindere clasică", k)


def extindere_ai(zona, retea0, colete_varf, k, rng):
    """Modulul 2 (K-means) + modulul 3 (Lagrange) la același buget de sertare."""
    noi, istoric_J, asign = kmeans_cu_centre_fixe(zona.P, colete_varf, retea0.pozitii, k, rng)
    poz = np.vstack([retea0.pozitii, noi])
    lam = np.bincount(asign, weights=colete_varf, minlength=len(poz))
    a = lam * cfg.TIMP_PASTRARE_ZILE
    # Rebalansare: un easybox de azi poate ceda cel mult un sfert din module (minimum 40 de sertare);
    # dacă după amplasare a rămas aproape fără clienți, coboară la 30 (candidat pentru relocare).
    # Easybox-urile noi au minimum 30 de sertare.
    c_min_existente = np.maximum(40, np.floor(retea0.sertare * cfg.PRAG_REBALANSARE / 10) * 10)
    fara_clienti = a[:len(retea0.sertare)] < cfg.PRAG_FARA_CLIENTI
    c_min_existente[fara_clienti] = cfg.SERTARE_MIN
    c_min = np.concatenate([c_min_existente, np.full(k, cfg.SERTARE_MIN)]).astype(float)
    c_max = np.full(len(poz), float(cfg.SERTARE_MAX))
    C_total = retea0.sertare.sum() + k * cfg.SERTARE_PER_EASYBOX_NOU
    c_continuu, z = aloca_lagrange(a, c_min, c_max, C_total)
    sertare = rotunjeste_la_module(c_continuu, c_min, C_total)
    detalii = {"istoric_J": istoric_J, "asignare": asign, "z": z, "ocupare": a, "fara_clienti": fara_clienti,
               "c_continuu": c_continuu, "c_min": c_min, "C_total": C_total}
    return Retea(poz, sertare, "Extindere cu AI", k), detalii
