"""
Graficele proiectului, salvate ca PNG:
  * rezultate/            – pentru README și raport;
  * rezultate/prezentare/ – aceleași grafice, cu text mare și fără titlu, pentru slide-uri.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from . import config as cfg  # noqa: E402

AI = "#257de0"          # albastru: soluția cu AI
CLASIC = "#f47230"      # portocaliu: extinderea clasică
AZI = "#9c9c9c"         # gri: situația de azi / valorile reale
INK = "#191919"
TEXT2 = "#666666"
GRID = "#e7e7e7"
AXA = "#c2c2c2"
DEPARTE = "#f18a59"     # stare „problemă”: gospodării la peste 5 minute
LUNI = ["ian.", "feb.", "mar.", "apr.", "mai", "iun.", "iul.", "aug.", "sep.", "oct.", "nov.", "dec."]
NOTA = "Date simulate (model didactic) · Easybox Smart Network AI"

SCALA = 1.0             # 1.0 pentru README; mai mare pentru slide-uri (text mai mare, fără titluri)


def _fs(marime):
    return marime * SCALA


def _pentru_slide():
    return SCALA > 1.0


def stil():
    fonturi = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Inter" if "Inter" in fonturi else "DejaVu Sans",
        "font.size": _fs(10),
        "axes.edgecolor": AXA, "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": _fs(11.5), "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": _fs(9.5),
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.facecolor": "white",
    })


def _nr(x, zecimale=0):
    """Număr în format românesc: 12.345,6"""
    s = f"{x:,.{zecimale}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _titlu(ax, text):
    if not _pentru_slide():
        ax.set_title(text)


def _salveaza(fig, cale):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    jos = min(ax.get_tightbbox(r).y0 for ax in fig.axes) / fig.bbox.height   # sub etichetele axelor
    fig.text(0.01, jos - 0.02, NOTA, fontsize=_fs(7.5), color=TEXT2, ha="left", va="top")
    fig.savefig(cale, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _axa_luni(ax):
    def fmt(x, _):
        d = matplotlib.dates.num2date(x)
        return f"{LUNI[d.month - 1]} {d.year}" if d.month == 1 else LUNI[d.month - 1]
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))


def _panou_test(ax, dt, test_real, total_ai, total_naiv, mape_ai, mape_naiv):
    ax.plot(dt, test_real, color=INK, lw=1.4, label="Real")
    ax.plot(dt, total_ai, color=AI, lw=2, label=f"Prognoză AI (eroare medie {_nr(mape_ai, 1)}%)")
    ax.plot(dt, total_naiv, color=CLASIC, lw=2, label=f"Metoda naivă (eroare medie {_nr(mape_naiv, 1)}%)")
    _titlu(ax, "Test pe date nevăzute de model: octombrie–noiembrie 2026")
    ax.set_ylabel("colete / zi")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _nr(x)))
    ax.legend(loc="upper left", ncol=1)
    ax.set_ylim(0, max(test_real.max(), total_ai.max()) * 1.4)
    _axa_luni(ax)


def grafic_prognoza(zile, total_real, zile_test, test_real, total_ai, total_naiv, mape_ai, mape_naiv, cale,
                    dimensiune=None):
    stil()
    d = zile.astype("datetime64[D]").astype(object)
    dt = zile_test.astype("datetime64[D]").astype(object)
    if _pentru_slide():   # pe slide: doar perioada de test
        fig, jos = plt.subplots(figsize=dimensiune or (11, 5.4))
        _panou_test(jos, dt, test_real, total_ai, total_naiv, mape_ai, mape_naiv)
        _salveaza(fig, cale)
        return

    fig, (sus, jos) = plt.subplots(2, 1, figsize=dimensiune or (10, 6.6),
                                   gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.45})
    sus.plot(d, total_real, color=INK, lw=0.9)
    sus.axvspan(dt[0], dt[-1], color=GRID, lw=0)
    sus.set_title("Coletele livrate zilnic la easybox în zona pilot (ian. 2025 – nov. 2026)")
    sus.set_ylabel("colete / zi")
    sus.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _nr(x)))
    sus.set_ylim(0, total_real.max() * 1.3)
    bf25 = np.datetime64(cfg.BLACK_FRIDAY[2025], "D")
    sus.text(bf25.astype(object), total_real[(zile >= bf25) & (zile < bf25 + np.timedelta64(10, "D"))].max() * 1.06,
             "Black Friday 2025", ha="center", va="bottom", fontsize=_fs(8.5), color=TEXT2)
    sus.text((dt[0] - np.timedelta64(6, "D")), total_real.max() * 0.98, "Black Friday 2026 →",
             ha="right", va="center", fontsize=_fs(8.5), color=TEXT2)
    sus.text(dt[0], total_real.max() * 1.27, " test", fontsize=_fs(8.5), color=TEXT2, va="top")
    sus.set_xlim(d[0] - np.timedelta64(10, "D"), d[-1] + np.timedelta64(10, "D"))
    sus.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    sus.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{LUNI[matplotlib.dates.num2date(x).month - 1]} {matplotlib.dates.num2date(x).year}"))
    _panou_test(jos, dt, test_real, total_ai, total_naiv, mape_ai, mape_naiv)
    _salveaza(fig, cale)


def grafic_convergenta(istoric_mse, mse_optim, J_aleator, J_pp, cale, dimensiune=None):
    stil()
    fig, (st, dr) = plt.subplots(1, 2, figsize=dimensiune or (10, 3.8), gridspec_kw={"wspace": 0.3})
    dif = np.maximum(np.asarray(istoric_mse) - mse_optim, 1e-16)
    st.semilogy(np.arange(1, len(dif) + 1), dif, color=AI, lw=2)
    st.set_title("Gradient descent: distanța până la optim")
    st.set_xlabel("iterația")
    st.set_ylabel("MSE(b) − MSE(b*)")
    st.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"$10^{{{int(np.round(np.log10(y)))}}}$"))
    for J, culoare, eticheta in [(np.asarray(J_aleator), AZI, "pornire aleatoare\n(minim local)"),
                                 (np.asarray(J_pp), AI, "K-means++\n(soluția aleasă)")]:
        it = np.arange(1, len(J) + 1)
        dr.plot(it, J, color=culoare, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1)
        dr.text(it[-1] + 0.25, J[-1], eticheta, va="center", fontsize=_fs(8.5), color=INK)
    dr.set_title("K-means: funcția J scade la fiecare pas")
    dr.set_xlabel("iterația")
    dr.set_ylabel(r"$J = \sum_i \, w_i \cdot d_i^{\,2}$")
    dr.set_xlim(0.5, max(len(J_aleator), len(J_pp)) + 3)
    dr.set_ylim(0, max(J_aleator[0], J_pp[0]) * 1.1)
    dr.xaxis.set_major_locator(MaxNLocator(integer=True))
    dr.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _nr(y)))
    _salveaza(fig, cale)


def grafic_harta(zona, retea0, retea_ai, minute0, minute_ai, cale, dimensiune=None):
    stil()
    fig, axe = plt.subplots(1, 2, figsize=dimensiune or (11, 6.4), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.05})
    m0 = len(retea0.pozitii)
    g = zona.gospodarii
    titlu_ai = (f"Cu AI: +{retea_ai.nr_noi} easybox-uri" if _pentru_slide()
                else f"Cu AI: +{retea_ai.nr_noi} easybox-uri amplasate prin K-means")
    for ax, retea, minute, titlu in [(axe[0], retea0, minute0, "Azi"), (axe[1], retea_ai, minute_ai, titlu_ai)]:
        departe = minute > cfg.PRAG_MINUTE
        pct = g[departe].sum() / g.sum() * 100
        ax.scatter(*zona.P[~departe].T, s=g[~departe] / 14 * SCALA, color="#d9d9d9", lw=0, zorder=1,
                   label="gospodării la ≤ 5 min de un easybox")
        ax.scatter(*zona.P[departe].T, s=g[departe] / 14 * SCALA, color=DEPARTE, lw=0, zorder=1,
                   label="gospodării la > 5 min (problemă)")
        ax.scatter(*retea0.pozitii.T, marker="s", s=11 * SCALA, color=INK, lw=0, zorder=2, label="easybox existent")
        if len(retea.pozitii) > m0:
            ax.scatter(*retea.pozitii[m0:].T, marker="*", s=230 * SCALA, color=AI, edgecolor="white",
                       linewidth=1.2, zorder=3, label="easybox nou (AI)")
        detaliu = (f"{_nr(pct, 0)}% din gospodării la > 5 min" if _pentru_slide()
                   else f"{_nr(pct, 0)}% din gospodării la peste 5 minute de mers")
        ax.set_title(f"{titlu}\n{detaliu}", fontsize=_fs(11))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        for idx, nume in enumerate(zona.nume_cartiere):
            cx, cy = cfg.CARTIERE[idx][1], cfg.CARTIERE[idx][2]
            ax.text(cx, cy + cfg.CARTIERE[idx][3] * 1.55, nume, fontsize=_fs(8.5), color=TEXT2, ha="center",
                    zorder=4, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    axe[1].plot([4.5, 6.5], [-7.4, -7.4], color=INK, lw=1.5)
    axe[1].text(5.5, -7.25, "2 km", ha="center", va="bottom", fontsize=_fs(8.5), color=TEXT2)
    manere, etichete = axe[1].get_legend_handles_labels()
    fig.legend(manere, etichete, loc="upper center", ncol=2 if _pentru_slide() else 4,
               bbox_to_anchor=(0.5, 1.1 if _pentru_slide() else 1.03), markerscale=0.9)
    _salveaza(fig, cale)


def grafic_capacitate(a0, c0, a_ai, c_ai, z, cale, dimensiune=None):
    stil()
    fig, ax = plt.subplots(figsize=dimensiune or (8.6, 5.4))
    xmax = max(a0.max(), a_ai.max()) * 1.08
    ymax = max(c0.max(), c_ai.max()) * 1.08
    x = np.linspace(0, xmax, 200)
    ax.plot(x, x, color=INK, lw=1)
    ax.plot(x, x + z * np.sqrt(x), color=AI, lw=1.6)
    ax.scatter(a0, c0, s=26 * SCALA, color=AZI, edgecolor="white", linewidth=0.8, label="Azi", zorder=3)
    ax.scatter(a_ai, c_ai, s=26 * SCALA, color=AI, edgecolor="white", linewidth=0.8, label="Cu AI", zorder=4)
    ax.text(xmax * 0.7, xmax * 0.24, "c = a\nsub această linie, easybox-ul\neste plin aproape sigur",
            ha="left", va="top", fontsize=_fs(8.5), color=INK)
    if not _pentru_slide():   # pe slide, formula e scrisă pe slide
        formula = r"$c = a + " + _nr(z, 2).replace(",", "{,}") + r"\,\sqrt{a}$"
        ax.text(xmax * 0.03, ymax * 0.74, "linia albastră: " + formula + "\n(regula rădăcinii pătrate, din Lagrange)",
                ha="left", va="top", fontsize=_fs(9), color=AI)
    _titlu(ax, "Câte sertare primește fiecare easybox, față de câte sunt ocupate în ziua de vârf")
    ax.set_xlabel("a = sertare ocupate în medie în ziua de vârf (colete/zi × timp de păstrare)")
    ax.set_ylabel("c = numărul de sertare")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left")
    _salveaza(fig, cale)


def grafic_tinta(valori_k, pct_clasic, pct_ai, tinta, k_plan, cale, dimensiune=None, atins=True):
    stil()
    fig, ax = plt.subplots(figsize=dimensiune or (8.6, 4.8))
    pc, pa = np.asarray(pct_clasic) * 100, np.asarray(pct_ai) * 100
    ax.plot(valori_k, pc, color=CLASIC, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2,
            label="Extindere clasică")
    ax.plot(valori_k, pa, color=AI, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2,
            label="Extindere cu AI")
    ax.legend(loc="upper right")
    ax.axhline(tinta * 100, color=INK, lw=1)
    ax.text(valori_k[0], tinta * 100 + 0.2, f"ținta: cel mult {_nr(tinta * 100, 1 if tinta * 100 % 1 else 0)}%", ha="left", va="bottom",
            fontsize=_fs(9), color=INK)
    i = list(valori_k).index(k_plan)
    text = (f"AI atinge ținta cu {k_plan} easybox-uri noi" if atins
            else f"Nici cu {k_plan} easybox-uri noi AI nu atinge ținta")
    ax.annotate(text, (k_plan, pa[i]),
                xytext=(valori_k[0] + 1, tinta * 100 * 0.3), ha="left", va="center", fontsize=_fs(9), color=INK,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8, shrinkB=4))
    _titlu(ax, "Colete redirecționate la vârful Black Friday 2027, după numărul de easybox-uri noi")
    ax.set_xlabel("easybox-uri noi (fiecare = buget de 80 de sertare)")
    ax.set_ylabel("% colete redirecționate")
    ax.set_xlim(-1.5, valori_k[-1] + 1.5)
    ax.set_ylim(0, max(pc.max(), pa.max()) * 1.12)
    ax.set_xticks(valori_k[::2] if _pentru_slide() else valori_k)
    _salveaza(fig, cale)


def grafic_kpi(nume, pct_varf, minute, redir_an, cale, dimensiune=None):
    stil()
    culori = [AZI, CLASIC, AI]
    fig, axe = plt.subplots(1, 3, figsize=dimensiune or (11, 3.9), gridspec_kw={"wspace": 0.35})
    for ax, valori, titlu, fmt in [
        (axe[0], np.asarray(pct_varf) * 100, "Colete redirecționate\nîn ziua de vârf (%)", lambda v: f"{_nr(v, 1)}%"),
        (axe[1], minute, "Timp mediu de mers până\nla easybox (minute)", lambda v: _nr(v, 1)),
        (axe[2], np.asarray(redir_an) / 1000, "Colete redirecționate\npe an (mii)", lambda v: _nr(v, 1)),
    ]:
        x = np.arange(len(nume))
        ax.bar(x, valori, width=0.62, color=culori, edgecolor="white", linewidth=2)
        for xi, v in zip(x, valori):
            ax.text(xi, v + max(valori) * 0.03, fmt(v), ha="center", va="bottom", fontsize=_fs(9.5), color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(nume, fontsize=_fs(9))
        ax.set_title(titlu, fontsize=_fs(10.5))
        ax.set_ylim(0, max(valori) * 1.2)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    _salveaza(fig, cale)
