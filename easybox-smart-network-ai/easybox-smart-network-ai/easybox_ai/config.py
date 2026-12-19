"""
Parametrii și ipotezele modelului, toate într-un singur loc.

Ce e calibrat pe date publice despre Sameday (detalii și linkuri în README → Surse):
  * capacitatea medie a unui easybox: ~485.000 sertare / ~7.000 lockere ≈ 69 sertare (aici ~70)
  * timpul mediu de mers până la easybox în București: ~4 minute
  * vârful de Black Friday: volume de peste 2 ori mai mari decât într-o perioadă normală
  * creșterea anuală a volumelor: +16% (Black Friday 2026 față de 2025)
  * păstrarea în easybox: maximum 36 de ore de la notificare

Restul valorilor sunt IPOTEZE DIDACTICE (marcate ca atare). Datele sunt simulate.
"""

import numpy as np

SEED = 2026  # sămânța generatorului aleator: aceleași rezultate la fiecare rulare

# ---------------------------------------------------------------------------
# ZONA PILOT (simulată): cartiere din estul și sud-estul Bucureștiului
# Coordonate aproximative în km față de Piața Unirii (0, 0): x = est, y = nord.
# ---------------------------------------------------------------------------
CARTIERE = [
    # nume,         x,     y,    răspândire (km), nr. micro-zone, rată cumpărători online
    ("Centru",      0.0,   0.2,  0.55,            44,             0.62),
    ("Tineretului", 0.4,  -2.0,  0.55,            48,             0.60),
    ("Berceni",     1.3,  -5.4,  0.90,            80,             0.50),
    ("Vitan",       2.0,  -1.3,  0.55,            52,             0.56),
    ("Dristor",     3.1,  -0.4,  0.55,            56,             0.58),
    ("Titan",       5.4,  -0.7,  0.95,            92,             0.53),
    ("Pantelimon",  6.4,   2.2,  0.80,            64,             0.47),
    ("Iancului",    2.4,   1.3,  0.50,            40,             0.57),
    ("Obor",        1.5,   2.6,  0.50,            44,             0.55),
    ("Colentina",   3.5,   3.8,  0.90,            72,             0.49),
    ("Floreasca",  -0.2,   4.4,  0.55,            48,             0.70),
]
# O micro-zonă = un grup de blocuri (în medie ~210 gospodării); 640 de micro-zone în total.
GOSPODARII_MEDIAN = 200
GOSPODARII_SIGMA_LOG = 0.35
GOSPODARII_MIN, GOSPODARII_MAX = 80, 450

# ---------------------------------------------------------------------------
# REȚEAUA EXISTENTĂ (simulată): easybox-urile apar unde există parteneri
# (supermarketuri, benzinării, mall-uri) și în unele asociații de proprietari.
# ---------------------------------------------------------------------------
HUBURI_COMERCIALE = [(0.1, 0.1), (1.8, -0.8), (3.6, -0.8), (6.6, -1.0), (3.9, 1.7),
                     (1.8, 2.7), (1.6, -3.6), (1.3, -6.2), (0.6, 4.1), (5.2, 3.1)]
NR_EASYBOX_EXISTENTE = 165
PONDERE_LANGA_HUBURI = 0.20      # 20% în jurul marilor puncte comerciale, 80% la parteneri din cartiere
SIGMA_HUB_KM = 1.0               # răspândirea în jurul punctului comercial (cel mult 1 km)
ZI_DIMENSIONARE_ISTORICA = "2026-09-15"  # o zi obișnuită (marți) după care au fost dimensionate
REZERVA_ISTORICA = 2.2                   # capacitate ≈ 2,2 × ocuparea medie dintr-o zi obișnuită
ZGOMOT_MARIME = 0.25                     # spațiul disponibil la partener variază

# ---------------------------------------------------------------------------
# PROCESUL „ADEVĂRAT” AL CERERII (folosit DOAR ca să simulăm istoricul).
# Modelul AI nu vede aceste valori: trebuie să le învețe din date.
# ---------------------------------------------------------------------------
RATA_BAZA = 0.045        # colete easybox / gospodărie / zi lucrătoare (ian. 2025) – ipoteză
EFECT_ONLINE = 1.2       # sensibilitatea la rata de cumpărători online
EFECT_WEEKEND = 0.75     # -25% în weekend
EFECT_VARA = 0.90        # -10% în iulie–august
EFECT_BLACK_FRIDAY = 1.9 # ~ dublu față de normal (Sameday: „peste 2 ori” în vârf)
EFECT_DECEMBRIE = 1.35   # cumpărăturile de Crăciun (1–20 decembrie)
CRESTERE_ANUALA = 1.16   # +16% pe an
ZGOMOT_ZONA = 0.10       # preferințe locale nemăsurate (efect fix pe micro-zonă)
ZGOMOT_ZI = 0.08         # variații zilnice neprevăzute

DATA_START = "2025-01-01"
DATA_END = "2026-11-30"
TEST_START = "2026-10-01"   # antrenăm până pe 30.09.2026, testăm pe oct.–nov. 2026
BLACK_FRIDAY = {2025: "2025-11-07", 2026: "2026-11-06", 2027: "2027-11-05"}  # prima vineri din noiembrie
ZILE_CAMPANIE_BF = 10       # zilele cu livrări intense după Black Friday

AN_PLANIFICARE = 2027
ZI_VARF = "2027-11-08"      # luni, în campania Black Friday 2027: ziua pentru care dimensionăm rețeaua

# ---------------------------------------------------------------------------
# OPERAREA UNUI EASYBOX
# ---------------------------------------------------------------------------
TIMP_PASTRARE_ZILE = 0.6    # timpul mediu de la încărcare până la ridicare (~14 ore) – ipoteză
FACTOR_OCOL = 1.3           # distanța de mers ≈ 1,3 × distanța în linie dreaptă
VITEZA_MERS_KM_MIN = 0.08   # 4,8 km/h
PRAG_MINUTE = 5             # „aproape” = cel mult 5 minute de mers

# ---------------------------------------------------------------------------
# EXTINDEREA REȚELEI
# ---------------------------------------------------------------------------
SERTARE_PER_EASYBOX_NOU = 80   # bugetul de sertare adus de fiecare easybox nou
SERTARE_MIN = 30               # cel mai mic easybox
SERTARE_MAX = 250              # cele mai mari locații au ~250 de sertare
MODUL_SERTARE = 10             # capacitatea se modifică în module de 10 sertare – ipoteză
PRAG_FARA_CLIENTI = 10         # sub 10 sertare ocupate la vârf: easybox-ul a rămas practic fără clienți
PRAG_REBALANSARE = 0.75        # un easybox existent poate ceda cel mult un sfert din module (rebalansare)
TINTA_REDIRECTIONARE = 0.02    # ținta: max. 2% din colete redirecționate în ziua de vârf
VALORI_K = list(range(0, 81, 5))   # câte easybox-uri noi testăm: 0, 5, ..., 80

# ---------------------------------------------------------------------------
# ECONOMIE (ipoteze didactice, doar pentru ordinul de mărime)
# ---------------------------------------------------------------------------
COST_REDIRECTIONARE_LEI = 6.0     # manipulare și drum suplimentar pentru un colet redirecționat
COST_EASYBOX_NOU_LEI = 60_000     # echipament, montaj, conectare (80 de sertare)
COST_MUTARE_MODUL_LEI = 1_500     # mutarea unui modul de 10 sertare între două locații


def beta_adevarat():
    """Coeficienții procesului simulat, în aceeași ordine ca variabilele modelului."""
    b0 = np.log(RATA_BAZA) - EFECT_ONLINE * 0.55
    return np.array([
        b0,                          # termen liber
        1.0,                         # ln(gospodării): cererea e proporțională cu nr. de gospodării
        EFECT_ONLINE,                # rată online
        np.log(EFECT_WEEKEND),
        np.log(EFECT_VARA),
        np.log(EFECT_BLACK_FRIDAY),
        np.log(EFECT_DECEMBRIE),
        np.log(CRESTERE_ANUALA),     # trend (pe an)
    ])
