"""
MODULUL 3 – Câte sertare are nevoie fiecare easybox? (optimizare cu restricții)

1) Ocuparea medie (legea lui Little):   a = λ · T
       λ = colete pe zi, T = timpul mediu până la ridicare  =>  a = sertare ocupate în medie.
   Numărul de sertare ocupate N urmează o lege Poisson(a): media = dispersia = a,
   deci abaterea standard este √a. Pentru a mare, N ≈ Normal(a, √a).

2) Probabilitatea ca un colet să găsească easybox-ul PLIN (formula Erlang B):
       B(c, a) = (aᶜ / c!) / Σ_{k=0..c} (aᵏ / k!)
   calculată stabil prin recurența  B(0) = 1,  B(s) = a·B(s−1) / (s + a·B(s−1)).
   Coletele care găsesc easybox-ul plin sunt redirecționate (alt easybox sau SAMEDAY Point).

3) Împărțirea optimă a bugetului de sertare (metoda multiplicatorilor lui Lagrange):
   Scriem capacitatea ca  c_j = a_j + z_j·√a_j  (z_j = câte „abateri standard” de rezervă).
   Numărul mediu de colete care NU încap este  √a_j · G(z_j),  unde
       G(z) = φ(z) − z·(1 − Φ(z))      (φ, Φ = densitatea și funcția de repartiție normală).
   Problema:   min Σ_j √a_j · G(z_j)    cu restricția   Σ_j c_j = C_total
   L = Σ_j √a_j·G(z_j) + μ·(Σ_j c_j − C_total)
   ∂L/∂c_j = G'(z_j) + μ = −(1 − Φ(z_j)) + μ = 0   =>   Φ(z_j) = 1 − μ   =>   z_j = z* pentru toți j
   Deci  c_j = a_j + z*·√a_j  – „regula rădăcinii pătrate”: fiecare easybox primește aceeași
   probabilitate de a nu fi plin, iar rezerva crește cu √(ocupare), nu proporțional.
   ∂²L/∂c_j² = φ(z_j)/√a_j > 0 și derivatele mixte sunt 0  =>  Hessiana e diagonală cu elemente
   pozitive (Sylvester: toți minorii > 0)  =>  funcție convexă  =>  minim.
   Restricții practice: un easybox de azi cedează cel mult un sfert din module (c_j ≥ 75% din
   capacitatea actuală), un easybox are cel mult 250 de sertare; z* se găsește prin
   înjumătățirea intervalului.
"""

from math import erf

import numpy as np

from . import config as cfg


def phi(z):
    return np.exp(-np.asarray(z) ** 2 / 2) / np.sqrt(2 * np.pi)


def Phi(z):
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(z) / np.sqrt(2)))


def G(z):
    """Funcția de pierdere normală: E[(Z − z)⁺] pentru Z ~ N(0, 1)."""
    return phi(z) - z * (1 - Phi(z))


def erlang_b(c, a):
    """Probabilitatea de „easybox plin” pentru c sertare și ocupare medie a (merge și pe matrici)."""
    c, a = np.broadcast_arrays(np.asarray(c).astype(int), np.asarray(a, dtype=float))
    B = np.ones(a.shape)
    rezultat = np.where(c == 0, 1.0, 0.0)
    for s in range(1, int(c.max()) + 1):
        B = a * B / (s + a * B)
        rezultat = np.where(c == s, B, rezultat)
    return rezultat


def aloca_lagrange(a, c_min, c_max, C_total):
    """Soluția Lagrange cu limite: c_j = min(c_max, max(c_min_j, a_j + z*·√a_j)), cu Σ c_j = C_total."""
    if not (c_min.sum() <= C_total <= c_max.sum()):
        raise ValueError("Bugetul de sertare nu poate fi împărțit cu limitele date.")
    jos, sus = -20.0, 20.0
    for _ in range(200):                       # metoda înjumătățirii intervalului pentru z*
        z = (jos + sus) / 2
        c = np.clip(a + z * np.sqrt(a), c_min, c_max)
        if c.sum() > C_total:
            sus = z
        else:
            jos = z
    z = jos
    return np.clip(a + z * np.sqrt(a), c_min, c_max), z


def aloca_greedy(lam, a, c_min, C_total, modul=cfg.MODUL_SERTARE):
    """
    VERIFICARE: optimul exact, modul cu modul. Fiecare modul de 10 sertare merge acolo unde
    scade cel mai mult numărul de colete redirecționate (analiză marginală – varianta discretă
    a condiției Lagrange „beneficii marginale egale”). Erlang B e convexă în c, deci e optim.
    """
    c = c_min.astype(int).copy()
    R = lam * erlang_b(c, a)
    castig = R - lam * erlang_b(c + modul, a)
    for _ in range(int(round((C_total - c_min.sum()) / modul))):
        j = int(np.argmax(castig))
        c[j] += modul
        R[j] -= castig[j]
        castig[j] = R[j] - lam[j] * erlang_b(c[j] + modul, a[j])
    return c


def rotunjeste_la_module(c, c_min, C_total, modul=cfg.MODUL_SERTARE):
    """Transformă soluția continuă în module întregi de 10 sertare, păstrând bugetul total."""
    extra = (c - c_min) / modul
    module = np.floor(extra)
    lipsa = int(round((C_total - c_min.sum()) / modul - module.sum()))
    if lipsa > 0:
        module[np.argsort(-(extra - module))[:lipsa]] += 1   # metoda celor mai mari resturi
    return (c_min + modul * module).astype(int)
