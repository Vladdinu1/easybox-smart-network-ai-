"""
MODULUL 1 – Prognoza cererii (AI supervizat: regresie liniară multiplă).

Modelul:   ln(colete) = b0 + b1·ln(gospodării) + b2·rată_online + b3·weekend + b4·vară
                        + b5·Black_Friday + b6·decembrie + b7·trend
Pe scara logaritmică efectele devin procente: e^b5 − 1 = cu cât crește cererea la Black Friday.

Învățarea se face în două feluri care trebuie să dea ACELAȘI rezultat:
  1) Algebră liniară  – sistemul normal (XᵀX)·b = Xᵀy, rezolvat cu inversa matricei Gram;
  2) Analiză matematică – gradient descent: b ← b − η·∇MSE(b), cu η ales din valorile
     proprii ale Hessianei (η = 1/λ_max garantează convergența, pentru că η < 2/λ_max).
"""

import numpy as np


def standardizeaza(X):
    """Aduce coloanele (în afară de termenul liber) la medie 0 și abatere standard 1."""
    medii = X[:, 1:].mean(axis=0)
    abateri = X[:, 1:].std(axis=0)
    Xs = X.copy()
    Xs[:, 1:] = (X[:, 1:] - medii) / abateri
    return Xs, medii, abateri


def destandardizeaza(beta_s, medii, abateri):
    """Coeficienții pe scara originală a variabilelor (ca să îi putem interpreta)."""
    beta = np.empty_like(beta_s)
    beta[1:] = beta_s[1:] / abateri
    beta[0] = beta_s[0] - np.sum(beta_s[1:] * medii / abateri)
    return beta


def ecuatii_normale(X, y):
    """Metoda celor mai mici pătrate: b = (XᵀX)⁻¹ Xᵀy."""
    n = len(y)
    G = X.T @ X / n                     # matricea Gram (împărțită la n ca să fie pe scară lizibilă)
    det_G = np.linalg.det(G)
    if np.isclose(det_G, 0.0):
        raise ValueError("Matricea Gram este singulară (det = 0): variabilele sunt coliniare.")
    G_inv = np.linalg.inv(G)
    beta = G_inv @ (X.T @ y / n)
    return beta, G, det_G


def gradient_descent(X, y, max_iter=20_000, toleranta=1e-10):
    """
    Minimizează MSE(b) = (1/n)·||Xb − y||² pas cu pas.
      gradientul:  ∇MSE(b) = (2/n)·Xᵀ(Xb − y)
      Hessiana:    H = (2/n)·XᵀX  (constantă, pozitiv definită => funcție convexă => minim unic)
    Calculul folosește identitatea Xᵀ(Xb − y) = (XᵀX)b − Xᵀy, deci un pas costă cât o
    înmulțire 8×8, nu cât o trecere prin cele ~200.000 de rânduri.
    """
    n = len(y)
    XtX, Xty, yty = X.T @ X / n, X.T @ y / n, y @ y / n
    H = 2 * XtX
    valori_proprii = np.linalg.eigvalsh(H)
    eta = 1.0 / valori_proprii.max()
    beta = np.zeros(X.shape[1])
    istoric_mse = []
    for it in range(1, max_iter + 1):
        mse = beta @ XtX @ beta - 2 * beta @ Xty + yty
        istoric_mse.append(mse)
        gradient = 2 * (XtX @ beta - Xty)
        if np.linalg.norm(gradient) < toleranta:
            break
        beta = beta - eta * gradient
    return beta, np.array(istoric_mse), eta, valori_proprii, it


def metrici(y_real, y_pred):
    """MAE, RMSE și R² (coeficientul de determinație)."""
    e = y_real - y_pred
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e ** 2))
    r2 = 1 - np.sum(e ** 2) / np.sum((y_real - y_real.mean()) ** 2)
    return mae, rmse, r2


def prognoza_naiva(colete, idx_test):
    """
    Metoda de comparație („cum s-ar face fără AI”): media ultimelor 4 zile
    de același fel din săptămânile anterioare (ex.: media ultimelor 4 zile de luni).
    """
    return np.array([(colete[t - 7] + colete[t - 14] + colete[t - 21] + colete[t - 28]) / 4
                     for t in idx_test])
