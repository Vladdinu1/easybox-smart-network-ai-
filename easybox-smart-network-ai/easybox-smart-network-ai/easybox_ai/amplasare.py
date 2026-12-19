"""
MODULUL 2 – Unde punem easybox-urile noi? (AI nesupervizat: K-means ponderat)

Fiecare micro-zonă i are poziția p_i = (a_i, b_i) și o pondere w_i = numărul de colete
prognozat în ziua de vârf. Pentru un easybox nou din punctul (x, y), costul clienților lui este

        f(x, y) = Σ w_i · [(x − a_i)² + (y − b_i)²]

  * Derivatele parțiale:  ∂f/∂x = 2·Σ w_i (x − a_i) = 0   =>   x* = Σ w_i a_i / Σ w_i
                          ∂f/∂y = 2·Σ w_i (y − b_i) = 0   =>   y* = Σ w_i b_i / Σ w_i
    adică punctul optim este CENTRUL DE GREUTATE (media ponderată) al clienților.
  * Hessiana:  H = [[2W, 0], [0, 2W]], W = Σ w_i > 0. Criteriul lui Sylvester:
    Δ1 = 2W > 0 și Δ2 = 4W² > 0  =>  H pozitiv definită  =>  minim global.

K-means repetă doi pași până nu se mai schimbă nimic:
  (1) fiecare micro-zonă merge la cel mai apropiat easybox (existent sau nou);
  (2) fiecare easybox NOU se mută în centrul de greutate al clienților săi.
Easybox-urile existente rămân pe loc (nu le mutăm), deci cele noi „umplu golurile”.
Funcția J = Σ w_i · distanța² până la cel mai apropiat easybox scade la fiecare pas.
"""

import numpy as np

from . import config as cfg


def dist2(P, C):
    """Matricea distanțelor la pătrat: D[i, j] = ||p_i − c_j||²  (n × m)."""
    return ((P[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def _initializare(P, w, fixe, k, rng):
    """K-means++: alegem centrele de pornire cu probabilitate ∝ w_i · distanța² (zonele slab deservite)."""
    d = dist2(P, fixe).min(axis=1)          # distanța² până la cel mai apropiat centru de până acum
    noi = []
    for _ in range(k):
        p = w * d
        i = rng.choice(len(P), p=p / p.sum())
        noi.append(P[i])
        d = np.minimum(d, ((P - P[i]) ** 2).sum(axis=1))   # actualizăm doar cu centrul nou
    return np.array(noi, dtype=float)


def kmeans_cu_centre_fixe(P, w, fixe, k, rng, n_init=5, max_iter=200, pornire="++"):
    """
    Rulează K-means de n_init ori (pornește din puncte diferite) și păstrează cea mai bună soluție.
    pornire="++"      – K-means++ (folosit în soluție);
    pornire="aleator" – centre alese la întâmplare (doar pentru graficul de convergență).
    """
    m0 = len(fixe)
    if k == 0:
        D = dist2(P, fixe)
        return np.empty((0, 2)), [float((w * D.min(axis=1)).sum())], D.argmin(axis=1)
    cel_mai_bun = None
    for _ in range(n_init):
        if pornire == "++":
            noi = _initializare(P, w, fixe, k, rng)
        else:
            noi = P[rng.choice(len(P), k, replace=False)].astype(float)
        istoric_J = []
        for _ in range(max_iter):
            D = dist2(P, np.vstack([fixe, noi]))
            asignare = D.argmin(axis=1)                                  # pasul (1)
            istoric_J.append(float((w * D[np.arange(len(P)), asignare]).sum()))
            vechi = noi.copy()
            for j in range(k):                                          # pasul (2)
                clienti = asignare == m0 + j
                if clienti.any():
                    noi[j] = (w[clienti, None] * P[clienti]).sum(axis=0) / w[clienti].sum()
                else:   # easybox nou fără clienți: îl mutăm în zona cel mai prost deservită
                    noi[j] = P[np.argmax(w * D.min(axis=1))]
            if np.allclose(noi, vechi, atol=1e-10):
                break
        if cel_mai_bun is None or istoric_J[-1] < cel_mai_bun[1][-1]:
            cel_mai_bun = (noi.copy(), istoric_J, asignare.copy())
    return cel_mai_bun


def verificare_analiza(P, w, centru):
    """Gradientul și Hessiana lui f în punctul găsit (trebuie: gradient ≈ 0, H pozitiv definită)."""
    W = w.sum()
    gradient = 2 * (W * centru - (w[:, None] * P).sum(axis=0))
    H = 2 * W * np.eye(2)
    minori = (H[0, 0], np.linalg.det(H))
    return gradient, H, minori, np.linalg.eigvalsh(H)


def centre_forma_matriceala(P, w, asignare, m0, k):
    """
    Aceeași actualizare scrisă cu matrici:  C = (AᵀWA)⁻¹ · AᵀW · P
      A (n × k) – matricea de apartenență (A[i, j] = 1 dacă micro-zona i merge la easybox-ul nou j)
      W (n × n) – matricea diagonală a ponderilor w_i
      AᵀWA (k × k) – diagonală, cu cererea totală a fiecărui easybox nou (inversabilă dacă det ≠ 0)
    """
    A = np.zeros((len(P), k))
    noi = asignare >= m0
    A[np.where(noi)[0], asignare[noi] - m0] = 1.0
    W = np.diag(w)
    M = A.T @ W @ A
    return np.linalg.inv(M) @ A.T @ W @ P, M


def minute_de_mers(P, pozitii):
    """Timpul de mers (minute) de la fiecare micro-zonă la cel mai apropiat easybox."""
    d_km = np.sqrt(dist2(P, pozitii).min(axis=1))
    return cfg.FACTOR_OCOL * d_km / cfg.VITEZA_MERS_KM_MIN
