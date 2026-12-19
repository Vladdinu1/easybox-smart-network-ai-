"""
EASYBOX SMART NETWORK AI
Prognoza cererii, amplasarea și dimensionarea lockerelor easybox (studiu de caz: Sameday)
prin algebră liniară, analiză matematică și inteligență artificială.

Student: Dinu Vlad Marian, grupa 1035
Profesor coordonator: Covei Dragoș Pătru
ASE București – CSIE, anul I, disciplina Matematică

Rulare:      python main.py
Rezultate:   rezultate/ (grafice PNG, tabele CSV, raport.txt) și date/ (datele simulate)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from easybox_ai import config as cfg
from easybox_ai import grafice
from easybox_ai.amplasare import centre_forma_matriceala, dist2, kmeans_cu_centre_fixe, verificare_analiza
from easybox_ai.capacitate import Phi, aloca_greedy, erlang_b, phi
from easybox_ai.date_simulate import (NUME_VARIABILE, genereaza_retea_existenta, genereaza_zona,
                                      matrice_X, simuleaza_istoric, variabile_timp, zile_intre)
from easybox_ai.prognoza import (destandardizeaza, ecuatii_normale, gradient_descent, metrici,
                                 prognoza_naiva, standardizeaza)
from easybox_ai.scenarii import evalueaza, extindere_ai, extindere_clasica, redirectionari_pe_an

RADACINA = Path(__file__).resolve().parent
DATE = RADACINA / "date"
REZ = RADACINA / "rezultate"
ZI = np.timedelta64(1, "D")


class Raport:
    """Scrie tot ce apare pe ecran și în rezultate/raport.txt."""

    def __init__(self, cale):
        self.fisier = open(cale, "w", encoding="utf-8")
        self.ecran = sys.stdout

    def write(self, text):
        self.ecran.write(text)
        self.fisier.write(text)

    def flush(self):
        self.ecran.flush()
        self.fisier.flush()


def nr(x, zecimale=0):
    """Număr în format românesc: 12.345,6"""
    s = f"{x:,.{zecimale}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def sci(x):
    """Număr foarte mic/mare: 3,4e-11"""
    return f"{x:.1e}".replace(".", ",")


def pct(x, zecimale=1):
    return nr(100 * x, zecimale) + "%"


def pct_scurt(x):
    """Procent fără zecimale inutile: 2% în loc de 2,0%, dar 2,5% rămâne 2,5%."""
    v = 100 * x
    return nr(v, 0 if abs(v - round(v)) < 1e-9 else 1) + "%"


def titlu(text):
    print("\n" + text)
    print("-" * len(text))


def scrie_csv(cale, antet, randuri):
    with open(cale, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel afișează corect diacriticele
        w = csv.writer(f)
        w.writerow(antet)
        w.writerows(randuri)


def main(grafice_prezentare=True):
    """Rulează tot proiectul. grafice_prezentare=False sare peste graficele pentru slide-uri."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    DATE.mkdir(exist_ok=True)
    REZ.mkdir(exist_ok=True)
    ecran = sys.stdout
    sys.stdout = Raport(REZ / "raport.txt")
    try:
        ruleaza(grafice_prezentare)
    finally:
        sys.stdout.fisier.close()
        sys.stdout = ecran


def ruleaza(grafice_prezentare):

    print("=" * 80)
    print("   EASYBOX SMART NETWORK AI – prototip Python (studiu de caz: Sameday, date simulate)")
    print("=" * 80)

    # ======================================================================
    # 0. DATELE ZONEI PILOT
    # ======================================================================
    zona = genereaza_zona()
    retea0 = genereaza_retea_existenta(zona)
    zile, timp, X, colete = simuleaza_istoric(zona)
    T, n = colete.shape
    m0 = len(retea0.pozitii)

    titlu("0. Datele zonei pilot (simulate)")
    print(f"   Cartiere: {len(zona.nume_cartiere)} | micro-zone: {n} | gospodării: {nr(zona.gospodarii.sum())}")
    print(f"   Easybox-uri existente: {m0} | sertare: {nr(retea0.sertare.sum())} "
          f"(în medie {nr(retea0.sertare.mean())} pe easybox)")
    total_zi = colete.sum(axis=1)
    print(f"   Istoric: {zile[0]} → {zile[-1]} ({T} zile), {nr(colete.sum())} colete, "
          f"în medie {nr(total_zi.mean())}/zi, maximum {nr(total_zi.max())} ({zile[total_zi.argmax()]})")

    scrie_csv(DATE / "microzone.csv", ["id", "cartier", "x_km", "y_km", "gospodarii", "rata_online"],
              [[i, zona.nume_cartiere[zona.cartier[i]], round(zona.P[i, 0], 3), round(zona.P[i, 1], 3),
                int(zona.gospodarii[i]), round(zona.online[i], 3)] for i in range(n)])
    scrie_csv(DATE / "easybox_existente.csv", ["id", "x_km", "y_km", "sertare"],
              [[j, round(retea0.pozitii[j, 0], 3), round(retea0.pozitii[j, 1], 3), int(retea0.sertare[j])]
               for j in range(m0)])
    scrie_csv(DATE / "colete_zilnice_total.csv", ["data", "colete"],
              [[str(zile[t]), int(total_zi[t])] for t in range(T)])

    # ======================================================================
    # 1. PROGNOZA CERERII – regresie liniară multiplă (AI supervizat)
    # ======================================================================
    titlu("1. Prognoza cererii: regresie liniară multiplă pe ln(colete)")
    y = np.log(np.maximum(colete, 0.5)).ravel()
    antrenare = np.repeat(zile < np.datetime64(cfg.TEST_START), n)
    Xs_antr, medii, abateri = standardizeaza(X[antrenare])
    y_antr = y[antrenare]
    print(f"   Matricea X: {nr(X.shape[0])} rânduri (micro-zonă × zi) × {X.shape[1]} coloane; "
          f"antrenare pe {nr(antrenare.sum())} rânduri (până la {np.datetime64(cfg.TEST_START) - ZI})")

    beta_en, G, det_G = ecuatii_normale(Xs_antr, y_antr)
    print("\n   a) Algebră liniară – sistemul normal (XᵀX)·b = Xᵀy")
    print(f"      Matricea Gram G = XᵀX/n are {G.shape[0]}×{G.shape[1]} elemente; det(G) = {nr(det_G, 4)} ≠ 0")
    print("      => G este inversabilă și sistemul are soluție unică: b = G⁻¹ · (Xᵀy/n)")

    beta_gd, istoric_mse, eta, vp, iteratii = gradient_descent(Xs_antr, y_antr)
    mse_optim = np.mean((Xs_antr @ beta_en - y_antr) ** 2)
    print("\n   b) Analiză matematică – gradient descent: b ← b − η·∇MSE(b), cu ∇MSE(b) = (2/n)·Xᵀ(Xb − y)")
    print(f"      Hessiana H = (2/n)·XᵀX are valorile proprii între {nr(vp.min(), 4)} și {nr(vp.max(), 4)} (toate > 0)")
    print("      => H pozitiv definită => MSE este convexă => există un singur minim")
    print(f"      Pasul de învățare η = 1/λ_max = {nr(eta, 4)} (convergența cere η < 2/λ_max = {nr(2 / vp.max(), 4)})")
    print(f"      Datele standardizate dau λ_max/λ_min = {nr(vp.max() / vp.min(), 2)} → convergență în {iteratii} iterații")
    print(f"      Diferența maximă |b_GD − b_ecuații normale| = {sci(np.abs(beta_gd - beta_en).max())}  ✓ aceeași soluție")

    beta = destandardizeaza(beta_gd, medii, abateri)
    calibrare = colete.ravel()[antrenare].sum() / np.exp(X[antrenare] @ beta).sum()
    adevarat = cfg.beta_adevarat()

    def semn(v):
        return ("+" if v >= 0 else "−") + nr(abs(v), 1) + "%"

    interpretari = [
        "",
        f"+1% gospodării → +{nr(beta[1], 2)}% colete",
        f"+10 p.p. cumpărători online → {semn(100 * (np.exp(0.1 * beta[2]) - 1))} colete",
        f"{semn(100 * (np.exp(beta[3]) - 1))} colete în weekend",
        f"{semn(100 * (np.exp(beta[4]) - 1))} colete vara",
        f"{semn(100 * (np.exp(beta[5]) - 1))} colete în campania Black Friday",
        f"{semn(100 * (np.exp(beta[6]) - 1))} colete în 1–20 decembrie",
        f"{semn(100 * (np.exp(beta[7]) - 1))} colete pe an (creștere)",
    ]
    print("\n   c) Ce a învățat modelul, față de valorile folosite la simulare (pe care modelul nu le-a văzut):")
    print(f"      {'variabilă':<22} {'b învățat':>10} {'b adevărat':>11}   interpretare")
    for j, nume in enumerate(NUME_VARIABILE):
        print(f"      {nume:<22} {nr(beta[j], 4):>10} {nr(adevarat[j], 4):>11}   {interpretari[j]}")
    print(f"      (factorul de calibrare la revenirea din logaritm: {nr(calibrare, 4)})")
    scrie_csv(REZ / "coeficienti_model.csv", ["variabila", "b_invatat", "b_adevarat_simulare", "interpretare"],
              [[NUME_VARIABILE[j], round(beta[j], 5), round(adevarat[j], 5), interpretari[j]]
               for j in range(len(beta))])

    # Test pe date nevăzute
    idx_test = np.where(zile >= np.datetime64(cfg.TEST_START))[0]
    pred_ai = calibrare * np.exp(X[~antrenare] @ beta).reshape(len(idx_test), n)
    pred_naiv = prognoza_naiva(colete, idx_test)
    real = colete[idx_test]
    m_ai, m_naiv = metrici(real.ravel(), pred_ai.ravel()), metrici(real.ravel(), pred_naiv.ravel())
    tot_real, tot_ai, tot_naiv = real.sum(axis=1), pred_ai.sum(axis=1), pred_naiv.sum(axis=1)
    mape_ai = np.mean(np.abs(tot_ai - tot_real) / tot_real) * 100
    mape_naiv = np.mean(np.abs(tot_naiv - tot_real) / tot_real) * 100
    print(f"\n   d) Test pe {len(idx_test)} de zile nevăzute ({zile[idx_test[0]]} → {zile[idx_test[-1]]}):")
    print(f"      {'model':<40} {'MAE':>6} {'RMSE':>6} {'R²':>6} {'eroare medie/zi':>16}")
    print(f"      {'Metoda naivă (media ultimelor 4 săpt.)':<40} {nr(m_naiv[0], 2):>6} {nr(m_naiv[1], 2):>6} "
          f"{nr(m_naiv[2], 3):>6} {pct(mape_naiv / 100):>16}")
    print(f"      {'Prognoză AI (regresie)':<40} {nr(m_ai[0], 2):>6} {nr(m_ai[1], 2):>6} "
          f"{nr(m_ai[2], 3):>6} {pct(mape_ai / 100):>16}")
    print("      (MAE, RMSE: eroarea în colete pe micro-zonă și zi; eroarea medie/zi: pe totalul zonei pilot)")
    bf26 = np.datetime64(cfg.BLACK_FRIDAY[2026], "D")
    fereastra = (zile[idx_test] >= bf26) & (zile[idx_test] < bf26 + cfg.ZILE_CAMPANIE_BF * ZI)
    r, a_, n_ = tot_real[fereastra].sum(), tot_ai[fereastra].sum(), tot_naiv[fereastra].sum()
    print(f"      Campania Black Friday 2026 ({cfg.ZILE_CAMPANIE_BF} zile): real {nr(r)} colete | "
          f"AI {nr(a_)} ({semn(100 * (a_ / r - 1))}) | naiv {nr(n_)} ({semn(100 * (n_ / r - 1))})")

    # Prognoza pentru anul de planificare
    zile_plan = zile_intre(f"{cfg.AN_PLANIFICARE}-01-01", f"{cfg.AN_PLANIFICARE}-12-31")
    colete_plan = (calibrare * np.exp(matrice_X(zona, variabile_timp(zile_plan)) @ beta)).reshape(len(zile_plan), n)
    zi_varf = np.array([np.datetime64(cfg.ZI_VARF, "D")])
    colete_varf = calibrare * np.exp(matrice_X(zona, variabile_timp(zi_varf)) @ beta)
    print(f"\n   e) Prognoză {cfg.AN_PLANIFICARE}: {nr(colete_plan.sum())} colete în zona pilot; "
          f"ziua de vârf ({cfg.ZI_VARF}, campania Black Friday): {nr(colete_varf.sum())} colete")

    # ======================================================================
    # 2. DIAGNOSTIC – rețeaua de azi
    # ======================================================================
    titlu("2. Diagnostic: rețeaua de azi")
    ev_normal = evalueaza(zona, retea0, colete[np.where(zile == np.datetime64("2026-10-13"))[0][0]].astype(float))
    ev_bf26 = evalueaza(zona, retea0, colete[np.where(zile == bf26 + 3 * ZI)[0][0]].astype(float))
    ev0 = evalueaza(zona, retea0, colete_varf)
    print(f"   {'':<38} {'zi obișnuită':>14} {'vârf BF 2026':>14} {'vârf BF 2027':>14}")
    print(f"   {'':<38} {'(13.10.2026)':>14} {'(09.11.2026)':>14} {'(prognoză AI)':>14}")
    for eticheta, cheie, f in [("colete în ziua respectivă", "colete", lambda v: nr(v.sum())),
                               ("grad de ocupare a sertarelor", "grad_ocupare", pct),
                               ("colete redirecționate (easybox plin)", "pct_redirectionate", pct),
                               ("easybox-uri cu P(plin) > 5%", "easybox_critice", lambda v: f"{v} din {m0}")]:
        print(f"   {eticheta:<38} {f(ev_normal[cheie]):>14} {f(ev_bf26[cheie]):>14} {f(ev0[cheie]):>14}")
    print(f"   Timp mediu de mers până la easybox: {nr(ev0['minute_medii'], 2)} min; "
          f"gospodării la peste {cfg.PRAG_MINUTE} min: {pct(ev0['pct_departe'])}")
    print("   => Rețeaua e dimensionată pentru zilele obișnuite; la vârf, o parte din easybox-uri se umplu,")
    print("      iar cu +16% pe an problema se dublează în 2027 dacă nu schimbăm nimic.")

    # ======================================================================
    # 3. SCENARII: câte easybox-uri noi și cum le folosim
    # ======================================================================
    titlu("3. Scenarii la același buget: extindere clasică vs. extindere cu AI (ziua de vârf 2027)")
    print(f"   {'easybox-uri noi':>15} | {'clasic: redirecț.':>17} {'min. mers':>9} | "
          f"{'AI: redirecț.':>13} {'min. mers':>9}")
    rezultate_k = []
    for k in cfg.VALORI_K:
        rc = extindere_clasica(zona, retea0, colete_varf, k)
        ra, _ = extindere_ai(zona, retea0, colete_varf, k, np.random.default_rng(cfg.SEED + 100 + k))
        ec, ea = evalueaza(zona, rc, colete_varf), evalueaza(zona, ra, colete_varf)
        rezultate_k.append((k, ec["pct_redirectionate"], ec["minute_medii"], ea["pct_redirectionate"], ea["minute_medii"]))
        print(f"   {k:>15} | {pct(ec['pct_redirectionate'], 2):>17} {nr(ec['minute_medii'], 2):>9} | "
              f"{pct(ea['pct_redirectionate'], 2):>13} {nr(ea['minute_medii'], 2):>9}")
    scrie_csv(REZ / "scenarii_k.csv", ["easybox_noi", "clasic_pct_redirectionate", "clasic_minute",
                                       "ai_pct_redirectionate", "ai_minute"],
              [[k, round(a, 5), round(b, 3), round(c, 5), round(d, 3)] for k, a, b, c, d in rezultate_k])
    atins_ai = any(p <= cfg.TINTA_REDIRECTIONARE for _, _, _, p, _ in rezultate_k)
    k_plan = next((k for k, _, _, p, _ in rezultate_k if p <= cfg.TINTA_REDIRECTIONARE), cfg.VALORI_K[-1])
    k_clasic = next((k for k, p, _, _, _ in rezultate_k if p <= cfg.TINTA_REDIRECTIONARE), None)
    print(f"   Ținta: cel mult {pct_scurt(cfg.TINTA_REDIRECTIONARE)} colete redirecționate în ziua de vârf.")
    if atins_ai:
        print(f"   => AI atinge ținta cu {k_plan} easybox-uri noi; metoda clasică are nevoie de "
              + (f"{k_clasic}." if k_clasic is not None else f"peste {cfg.VALORI_K[-1]}."))
    else:
        print(f"   => Nici AI nu atinge ținta cu {cfg.VALORI_K[-1]} de easybox-uri noi; "
              f"mai jos sunt rezultatele pentru {k_plan}.")

    # ======================================================================
    # 4. AMPLASAREA (K-means) – detalii pentru soluția aleasă
    # ======================================================================
    retea_ai, det = extindere_ai(zona, retea0, colete_varf, k_plan, np.random.default_rng(cfg.SEED + 100 + k_plan))
    retea_clasic = extindere_clasica(zona, retea0, colete_varf, k_plan)
    noi = retea_ai.pozitii[m0:]
    titlu(f"4. Amplasarea celor {k_plan} easybox-uri noi: K-means ponderat (AI nesupervizat)")
    J = det["istoric_J"]
    J0 = (colete_varf * dist2(zona.P, retea0.pozitii).min(axis=1)).sum()
    print(f"   Funcția J = Σ wᵢ·distanța² (colete × km²): {nr(J0)} fără easybox-uri noi → {nr(J[-1])} cu cele "
          f"{k_plan} noi (−{pct(1 - J[-1] / J0, 0)}); soluția = cea mai bună din 5 porniri K-means++")
    _, J_demo, _ = kmeans_cu_centre_fixe(zona.P, colete_varf, retea0.pozitii, k_plan,
                                         np.random.default_rng(cfg.SEED + 7), n_init=1, pornire="aleator")
    print(f"   K-means++ (pornire inteligentă): J ajunge la {nr(J[-1])} în {len(J)} iterații")
    print(f"   Demonstrație cu pornire aleatoare: J scade de la {nr(J_demo[0])} la {nr(J_demo[-1])} în "
          f"{len(J_demo)} iterații, fără să crească vreodată, dar se oprește într-un minim local mai slab (grafic 02)")
    clienti = det["asignare"] == m0
    grad, H, minori, _ = verificare_analiza(zona.P[clienti], colete_varf[clienti], noi[0])
    print("   Verificare pentru easybox-ul nou nr. 1 (analiză matematică):")
    print(f"      punctul optim (x*, y*) = ({nr(noi[0, 0], 3)}; {nr(noi[0, 1], 3)}) km = media ponderată a clienților lui")
    print(f"      ∇f(x*, y*) = ({sci(grad[0])}; {sci(grad[1])}) ≈ (0; 0)  ✓ punct staționar")
    print(f"      Hessiana H = [[{nr(H[0, 0], 1)}; 0], [0; {nr(H[1, 1], 1)}]]: Δ1 = {nr(minori[0], 1)} > 0, "
          f"Δ2 = {nr(minori[1], 1)} > 0  ✓ minim (criteriul lui Sylvester)")
    C_mat, M = centre_forma_matriceala(zona.P, colete_varf, det["asignare"], m0, k_plan)
    print("   Verificare în formă matriceală (algebră liniară): C = (AᵀWA)⁻¹·AᵀW·P")
    print(f"      AᵀWA este diagonală {k_plan}×{k_plan}, det = {sci(np.linalg.det(M))} ≠ 0; "
          f"diferența față de K-means: {sci(np.abs(C_mat - noi).max())}  ✓")

    # ======================================================================
    # 5. CAPACITATEA (Lagrange + Erlang B)
    # ======================================================================
    titlu("5. Câte sertare: multiplicatorii lui Lagrange + formula Erlang B")
    a, z = det["ocupare"], det["z"]
    c_cont, c_min = det["c_continuu"], det["c_min"]
    liber = (c_cont > c_min + 1e-6) & (c_cont < cfg.SERTARE_MAX - 1e-6)
    mu = 1 - Phi(z)
    zj = (c_cont[liber] - a[liber]) / np.sqrt(a[liber])
    print(f"   Buget: {nr(det['C_total'])} sertare = {nr(retea0.sertare.sum())} existente + {k_plan} × "
          f"{cfg.SERTARE_PER_EASYBOX_NOU} noi")
    print(f"   Soluția: c_j = a_j + z*·√a_j, cu z* = {nr(z, 3)} (rezerva în „abateri standard” √a_j)")
    print(f"   Multiplicatorul Lagrange μ = 1 − Φ(z*) = {nr(mu, 4)}; fiecare easybox are aceeași "
          f"probabilitate Φ(z*) = {pct(Phi(z))} de a nu se umple")
    print(f"   Condiția ∂L/∂c_j = 0 la cele {int(liber.sum())} easybox-uri fără limită activă: "
          f"max |−(1 − Φ(z_j)) + μ| = {sci(np.abs(-(1 - Phi(zj)) + mu).max())}  ✓")
    hess = phi(z) / np.sqrt(a[liber])
    print(f"   Hessiana lui L este diagonală, cu elemente φ(z*)/√a_j între {nr(hess.min(), 4)} și "
          f"{nr(hess.max(), 4)} (toate > 0)  ✓ minim")
    print(f"   Limite active: {int((c_cont <= c_min + 1e-6).sum())} easybox-uri la minimul permis, "
          f"{int((c_cont >= cfg.SERTARE_MAX - 1e-6).sum())} la maximul de {cfg.SERTARE_MAX} sertare")
    ea_plan = evalueaza(zona, retea_ai, colete_varf)
    lam = ea_plan["colete"]
    c_greedy = aloca_greedy(lam, a, c_min, det["C_total"])
    redir_greedy = (lam * erlang_b(c_greedy, a)).sum()
    print(f"   Verificare cu optimul exact (modul cu modul): Lagrange {pct(ea_plan['pct_redirectionate'], 2)} "
          f"vs. optim {pct(redir_greedy / lam.sum(), 2)} colete redirecționate  ✓ foarte aproape")
    sert_ex = retea_ai.sertare[:m0]
    mutate = int(np.maximum(retea0.sertare - sert_ex, 0).sum() // cfg.MODUL_SERTARE)
    adaugate = int(np.maximum(sert_ex - retea0.sertare, 0).sum() // cfg.MODUL_SERTARE)
    print("   În practică:")
    print(f"      • {mutate} module de 10 sertare se mută de la easybox-uri subutilizate (cel mult un sfert din fiecare);")
    print(f"      • {adaugate} module se adaugă la easybox-urile aglomerate;")
    print(f"      • {k_plan} easybox-uri noi, cu {nr(retea_ai.sertare[m0:].sum())} sertare în total "
          f"(între {retea_ai.sertare[m0:].min()} și {retea_ai.sertare[m0:].max()} fiecare);")
    print(f"      • {int(det['fara_clienti'].sum())} easybox-uri existente rămân aproape fără clienți "
          f"(sub {cfg.PRAG_FARA_CLIENTI} sertare ocupate la vârf): coboară la {cfg.SERTARE_MIN} de sertare "
          "și devin candidate pentru relocare.")

    # ======================================================================
    # 6. COMPARAȚIA FINALĂ ȘI IMPACTUL ECONOMIC
    # ======================================================================
    titlu(f"6. Rezultat final (k = {k_plan} easybox-uri noi) și impact economic (ipoteze didactice)")
    scenarii = [("Azi", retea0), (f"Clasic (+{k_plan})", retea_clasic), (f"AI (+{k_plan})", retea_ai)]
    ev = {nume: evalueaza(zona, r, colete_varf) for nume, r in scenarii}
    an = {nume: redirectionari_pe_an(zona, r, colete_plan).sum() for nume, r in scenarii}
    print(f"   {'indicator':<42}" + "".join(f"{nume:>16}" for nume, _ in scenarii))
    for eticheta, f in [
        ("colete redirecționate în ziua de vârf", lambda e, _: f"{nr(e['redirectionate'])} ({pct(e['pct_redirectionate'])})"),
        ("easybox-uri cu P(plin) > 5% la vârf", lambda e, _: str(e["easybox_critice"])),
        (f"colete redirecționate în tot anul {cfg.AN_PLANIFICARE}", lambda _, v: nr(v)),
        ("timp mediu de mers (minute)", lambda e, _: nr(e["minute_medii"], 2)),
        (f"gospodării la peste {cfg.PRAG_MINUTE} min de mers", lambda e, _: pct(e["pct_departe"])),
    ]:
        print(f"   {eticheta:<42}" + "".join(f"{f(ev[nume], an[nume]):>16}" for nume, _ in scenarii))

    nume_c, nume_a = scenarii[1][0], scenarii[2][0]
    cost = {nume: an[nume] * cfg.COST_REDIRECTIONARE_LEI for nume, _ in scenarii}
    investitie_ai = k_plan * cfg.COST_EASYBOX_NOU_LEI + mutate * cfg.COST_MUTARE_MODUL_LEI
    print(f"\n   Cost anual al redirecționărilor ({nr(cfg.COST_REDIRECTIONARE_LEI)} lei/colet): "
          f"azi {nr(cost['Azi'])} lei | clasic {nr(cost[nume_c])} lei | AI {nr(cost[nume_a])} lei")
    print(f"   Investiția pentru ținta de {pct_scurt(cfg.TINTA_REDIRECTIONARE)} colete redirecționate la vârf"
          + (":" if atins_ai else " (AI nu o atinge în intervalul testat; cifrele sunt pentru ultimul pas):"))
    print(f"      AI:     {k_plan} easybox-uri × {nr(cfg.COST_EASYBOX_NOU_LEI)} lei + {mutate} module mutate × "
          f"{nr(cfg.COST_MUTARE_MODUL_LEI)} lei = {nr(investitie_ai)} lei")
    if k_clasic is not None:
        investitie_clasic = k_clasic * cfg.COST_EASYBOX_NOU_LEI
        print(f"      Clasic: {k_clasic} easybox-uri × {nr(cfg.COST_EASYBOX_NOU_LEI)} lei = {nr(investitie_clasic)} lei")
        print(f"      => economie cu AI: {nr(investitie_clasic - investitie_ai)} lei "
              f"({pct(1 - investitie_ai / investitie_clasic, 0)} mai puțin), plus clienți mai aproape de easybox")
    else:
        print(f"      Clasic: peste {cfg.VALORI_K[-1]} easybox-uri (peste "
              f"{nr(cfg.VALORI_K[-1] * cfg.COST_EASYBOX_NOU_LEI)} lei)")

    # Tabele cu recomandările
    centre_cart = np.array([[c[1], c[2]] for c in cfg.CARTIERE])
    p_plin_ai = ev[nume_a]["p_plin"]
    scrie_csv(REZ / "easybox_noi_AI.csv",
              ["id", "cartier_apropiat", "x_km", "y_km", "colete_zi_varf", "sertare_ocupate_medie",
               "sertare_recomandate", "probabilitate_plin"],
              [[m0 + j, zona.nume_cartiere[((centre_cart - noi[j]) ** 2).sum(axis=1).argmin()],
                round(noi[j, 0], 3), round(noi[j, 1], 3), round(lam[m0 + j], 1), round(a[m0 + j], 1),
                int(retea_ai.sertare[m0 + j]), round(p_plin_ai[m0 + j], 4)] for j in range(k_plan)])
    p_plin0 = ev["Azi"]["p_plin"]
    scrie_csv(REZ / "capacitati_recomandate.csv",
              ["id", "tip", "x_km", "y_km", "sertare_azi", "sertare_AI", "diferenta", "prob_plin_azi",
               "prob_plin_AI"],
              [[j, "existent" if j < m0 else "nou", round(retea_ai.pozitii[j, 0], 3), round(retea_ai.pozitii[j, 1], 3),
                int(retea0.sertare[j]) if j < m0 else 0, int(retea_ai.sertare[j]),
                int(retea_ai.sertare[j] - (retea0.sertare[j] if j < m0 else 0)),
                round(p_plin0[j], 4) if j < m0 else "", round(p_plin_ai[j], 4)] for j in range(len(retea_ai.pozitii))])

    # ======================================================================
    # 7. GRAFICE
    # ======================================================================
    grafice.grafic_prognoza(zile, total_zi, zile[idx_test], tot_real, tot_ai, tot_naiv, mape_ai, mape_naiv,
                            REZ / "01_prognoza_cererii.png")
    grafice.grafic_convergenta(istoric_mse, mse_optim, J_demo, J, REZ / "02_convergenta_algoritmi.png")
    grafice.grafic_harta(zona, retea0, retea_ai, ev["Azi"]["minute"], ev[nume_a]["minute"],
                         REZ / "03_harta_amplasare.png")
    grafice.grafic_capacitate(ev["Azi"]["ocupare"], retea0.sertare, a, retea_ai.sertare, z,
                              REZ / "04_capacitate_lagrange.png")
    grafice.grafic_tinta([r[0] for r in rezultate_k], [r[1] for r in rezultate_k], [r[3] for r in rezultate_k],
                         cfg.TINTA_REDIRECTIONARE, k_plan, REZ / "05_tinta_vs_numar_easybox.png", atins=atins_ai)
    grafice.grafic_kpi(["Azi", f"Clasic\n(+{k_plan})", f"AI\n(+{k_plan})"],
                       [ev[nume]["pct_redirectionate"] for nume, _ in scenarii],
                       [ev[nume]["minute_medii"] for nume, _ in scenarii],
                       [an[nume] for nume, _ in scenarii], REZ / "06_comparatie_scenarii.png")

    # Cifrele cheie, într-un fișier JSON (ușor de citit din alte programe)
    rezumat = {
        "k_plan": k_plan, "k_clasic": k_clasic, "tinta": cfg.TINTA_REDIRECTIONARE, "tinta_atinsa_ai": atins_ai,
        "pct_varf": {"azi": ev["Azi"]["pct_redirectionate"], "clasic": ev[nume_c]["pct_redirectionate"],
                     "ai": ev[nume_a]["pct_redirectionate"]},
        "colete_varf": {"azi": ev["Azi"]["redirectionate"], "clasic": ev[nume_c]["redirectionate"],
                        "ai": ev[nume_a]["redirectionate"]},
        "redirectionate_an": {"azi": an["Azi"], "clasic": an[nume_c], "ai": an[nume_a]},
        "minute": {"azi": ev["Azi"]["minute_medii"], "clasic": ev[nume_c]["minute_medii"],
                   "ai": ev[nume_a]["minute_medii"]},
        "pct_departe": {"azi": ev["Azi"]["pct_departe"], "ai": ev[nume_a]["pct_departe"]},
        "critice": {"azi": ev["Azi"]["easybox_critice"], "clasic": ev[nume_c]["easybox_critice"],
                    "ai": ev[nume_a]["easybox_critice"]},
        "diagnostic": {"zi_obisnuita": ev_normal["pct_redirectionate"], "bf_2026": ev_bf26["pct_redirectionate"],
                       "bf_2027": ev0["pct_redirectionate"]},
        "investitie_ai": investitie_ai,
        "investitie_clasic": k_clasic * cfg.COST_EASYBOX_NOU_LEI if k_clasic is not None else None,
        "eroare_ai": mape_ai / 100, "eroare_naiv": mape_naiv / 100, "r2_ai": m_ai[2], "r2_naiv": m_naiv[2],
        "efecte": {"black_friday": np.exp(beta[5]) - 1, "decembrie": np.exp(beta[6]) - 1,
                   "weekend": np.exp(beta[3]) - 1, "vara": np.exp(beta[4]) - 1, "trend": np.exp(beta[7]) - 1},
        "det_G": det_G, "iteratii_gd": iteratii, "scadere_J": 1 - J[-1] / J0, "z": z, "phi_z": Phi(z),
        "module_mutate": mutate, "module_adaugate": adaugate, "relocare": int(det["fara_clienti"].sum()),
        "scenarii_k": [[k, a, c] for k, a, _, c, _ in rezultate_k],
    }
    with open(REZ / "rezumat.json", "w", encoding="utf-8") as f:
        json.dump(rezumat, f, ensure_ascii=False, indent=1, default=float)

    if not grafice_prezentare:
        print("\n   Fișiere salvate: rezultate/ (6 grafice PNG, 5 tabele CSV, raport.txt, rezumat.json) "
              "și date/ (3 fișiere CSV)")
        print("=" * 80)
        return

    # Aceleași grafice cu text mare, pentru slide-uri
    PREZ = REZ / "prezentare"
    PREZ.mkdir(exist_ok=True)
    grafice.SCALA = 1.6
    grafice.grafic_prognoza(zile, total_zi, zile[idx_test], tot_real, tot_ai, tot_naiv, mape_ai, mape_naiv,
                            PREZ / "prognoza.png", dimensiune=(12, 5.6))
    grafice.grafic_harta(zona, retea0, retea_ai, ev["Azi"]["minute"], ev[nume_a]["minute"],
                         PREZ / "harta.png", dimensiune=(12, 7))
    grafice.grafic_capacitate(ev["Azi"]["ocupare"], retea0.sertare, a, retea_ai.sertare, z,
                              PREZ / "capacitate.png", dimensiune=(12, 6.6))
    grafice.grafic_tinta([r[0] for r in rezultate_k], [r[1] for r in rezultate_k], [r[3] for r in rezultate_k],
                         cfg.TINTA_REDIRECTIONARE, k_plan, PREZ / "tinta.png", dimensiune=(12, 6.2), atins=atins_ai)
    grafice.grafic_kpi(["Azi", f"Clasic\n(+{k_plan})", f"AI\n(+{k_plan})"],
                       [ev[nume]["pct_redirectionate"] for nume, _ in scenarii],
                       [ev[nume]["minute_medii"] for nume, _ in scenarii],
                       [an[nume] for nume, _ in scenarii], PREZ / "comparatie.png", dimensiune=(15, 5.6))
    grafice.SCALA = 1.0
    print("\n   Fișiere salvate: rezultate/ (6 grafice PNG, 5 tabele CSV, raport.txt, rezumat.json), "
          "rezultate/prezentare/ (graficele pentru slide-uri) și date/ (3 fișiere CSV)")
    print("=" * 80)


if __name__ == "__main__":
    main()
