# Easybox Smart Network AI

**Prognoza cererii, amplasarea și dimensionarea lockerelor easybox (studiu de caz: Sameday) prin algebră liniară, analiză matematică și inteligență artificială**

* **Universitate:** Academia de Studii Economice din București (ASE)
* **Facultate:** Cibernetică, Statistică și Informatică Economică (CSIE)
* **Disciplina:** Matematică (Anul I)
* **Student:** Dinu Vlad Marian, grupa 1035
* **Profesor coordonator:** Covei Dragoș Pătru

> Proiect academic independent, fără legătură cu Sameday sau eMAG. Datele zonei pilot sunt **simulate**. Cifrele despre Sameday provin din surse publice (vezi [Surse](#surse)).

---

## Pe scurt

| | |
|---|---|
| **Firma** | **Sameday** (grupul eMAG): cea mai mare rețea de lockere din România, peste 7.000 de easybox-uri |
| **Problema** | La Black Friday numărul de colete se dublează. Easybox-urile din zonele aglomerate se umplu, iar coletele sunt redirecționate către alt easybox sau către un SAMEDAY Point |
| **Soluția** | Un sistem AI în 3 pași: **prognozează** câte colete vin, **alege** unde se pun easybox-urile noi și **împarte** sertarele acolo unde e nevoie de ele |
| **Rezultat (simulare)** | La vârful Black Friday 2027, coletele redirecționate scad de la **14,9% la 1,9%** cu 35 de easybox-uri noi. Metoda clasică ar avea nevoie de 65. Timpul mediu de mers până la easybox scade de la **4,4 la 3,3 minute** |

---

## 1. Firma și problema

**Sameday** este compania de curierat din grupul eMAG care a introdus livrarea la easybox în România. În 2026 avea peste 7.000 de easybox-uri, cu aproximativ 485.000 de sertare (cu 31% mai multe decât cu un an înainte). La nivel național există un locker Sameday la aproximativ 3.000 de locuitori.

**Problema apare la vârfuri.** Pentru Black Friday 2026, Sameday a estimat aproape 10 milioane de colete în campanie, de peste 2 ori mai mult decât într-o perioadă normală, cu un vârf de peste 925.000 de colete într-o singură zi. Aproximativ 7 din 10 colete ajung la easybox.

Numărul de sertare al unui easybox este însă fix. Ce se întâmplă când e plin este scris chiar în condițiile Sameday: coletul **este redirecționat** către un alt easybox din apropiere sau către un SAMEDAY Point, iar clientul este anunțat. Măsurile luate azi arată că presiunea e reală:

* în campania din noiembrie, toate coletele au aceeași perioadă de păstrare, de **36 de ore**, indiferent de ziua în care ajung în easybox;
* rețeaua SAMEDAY Point a fost extinsă special pentru a adăuga capacitate în zonele cu cerere mare;
* serviciul nou **Rent-a-Box** (închirierea sertarelor) va folosi aceleași sertare, deci concurența pe capacitate crește.

> **Întrebarea proiectului:** cum folosim AI ca să existe sertare libere în ziua de vârf, cu cât mai puține investiții?

---

## 2. Ce schimbăm

| | Azi (cum presupunem că se face) | Cu Easybox Smart Network AI |
|---|---|---|
| **Planificarea capacității** | după cererea dintr-o zi obișnuită, cu o rezervă fixă | după **prognoza vârfului** (Black Friday + creșterea anuală) |
| **Unde apar easybox-uri noi** | unde există un partener sau lângă cele care se umplu | unde **lipsește acoperirea**: K-means pe cererea prognozată |
| **Câte sertare are fiecare** | mărimi standard | calculate pentru fiecare locație cu **regula rădăcinii pătrate** (Lagrange) |
| **Modulele existente** | rămân unde au fost montate | se **mută** de la easybox-urile subutilizate la cele aglomerate |
| **Cum se decide** | reactiv, după ce apar probleme | o dată pe an, înainte de vârf, cu ținta **max. 2% colete redirecționate** |

Planul complet de implementare (etape, buget, KPI, riscuri) este în [`docs/PLAN.md`](docs/PLAN.md).

---

## 3. Cum funcționează

```mermaid
flowchart LR
    A["Istoric colete<br/>pe micro-zone"] --> B["Modulul 1: prognoza cererii<br/>regresie + gradient descent"]
    B --> C["Colete în ziua<br/>de vârf 2027"]
    C --> D["Modulul 2: amplasare<br/>K-means ponderat"]
    C --> E["Modulul 3: capacitate<br/>Lagrange + Erlang B"]
    D --> E
    E --> F["Recomandări: easybox-uri noi,<br/>sertare, module de mutat"]
```

Zona pilot are **11 cartiere din estul și sud-estul Bucureștiului**, împărțite în 640 de micro-zone (grupuri de blocuri, ~210 gospodării fiecare), și **165 de easybox-uri** existente. Toate sunt simulate, cu ordine de mărime luate din datele publice ale Sameday.

### Modulul 1 – Prognoza cererii (AI supervizat)

Modelul învață din istoricul ian. 2025 – sep. 2026 câte colete primește fiecare micro-zonă:

```math
\ln(\text{colete}) = b_0 + b_1 \ln(\text{gospodării}) + b_2 \cdot \text{rată online} + b_3 \cdot \text{weekend} + b_4 \cdot \text{vară} + b_5 \cdot \text{Black Friday} + b_6 \cdot \text{decembrie} + b_7 \cdot \text{trend}
```

Pe scara logaritmică, coeficienții devin procente: $`e^{b_5} - 1`$ arată cu cât crește cererea la Black Friday.

Coeficienții se calculează în **două feluri**, care trebuie să dea același rezultat:

1. **Algebră liniară:** sistemul normal $`(X^T X)\,b = X^T y`$, cu matricea Gram $`G = X^T X / n`$ ($`\det G = 0{,}94 \neq 0`$, deci inversabilă) și $`b = G^{-1} X^T y / n`$.
2. **Analiză matematică (gradient descent):** $`b \leftarrow b - \eta \nabla \text{MSE}(b)`$, cu $`\nabla \text{MSE}(b) = \frac{2}{n} X^T (Xb - y)`$. Hessiana $`H = \frac{2}{n} X^T X`$ are valorile proprii între 1,52 și 2,44, toate pozitive, deci MSE e convexă și are un singur minim. Pasul $`\eta = 1/\lambda_{max}`$ respectă condiția de convergență $`\eta < 2/\lambda_{max}`$.

Cele două metode dau aceeași soluție (diferență de $`3{,}5 \cdot 10^{-11}`$), după 22 de iterații de gradient descent.

**Ce a învățat modelul:** Black Friday +97%, decembrie +37%, weekend −27%, vară −11%, creștere +17% pe an. Valorile folosite la simulare erau +90%, +35%, −25%, −10% și +16%, deci modelul le-a regăsit doar din date.

**Test pe date nevăzute (oct.–nov. 2026, include Black Friday 2026):**

| Model | MAE | RMSE | R² | Eroare medie pe totalul zilei |
|---|---:|---:|---:|---:|
| Metoda naivă (media ultimelor 4 săptămâni) | 4,49 | 6,24 | 0,300 | 15,5% |
| **Prognoză AI (regresie)** | **3,18** | **4,14** | **0,692** | **2,3%** |

În cele 10 zile de Black Friday 2026, metoda naivă a subestimat coletele cu 44,6%. Prognoza AI a greșit cu +4,6%.

![Prognoza cererii](rezultate/01_prognoza_cererii.png)

### Modulul 2 – Unde punem easybox-urile noi (AI nesupervizat: K-means ponderat)

Fiecare micro-zonă $`i`$ are poziția $`(a_i, b_i)`$ și ponderea $`w_i`$ = coletele prognozate în ziua de vârf. Pentru un easybox nou în punctul $`(x, y)`$, costul clienților lui este:

```math
f(x, y) = \sum_i w_i \left[(x - a_i)^2 + (y - b_i)^2\right]
```

* **Derivatele parțiale:** $`\frac{\partial f}{\partial x} = 2 \sum_i w_i (x - a_i) = 0 \Rightarrow x^* = \frac{\sum_i w_i a_i}{\sum_i w_i}`$ și la fel pentru $`y^*`$. Punctul optim este **centrul de greutate** al clienților.
* **Hessiana:** $`H = \begin{pmatrix} 2W & 0 \\ 0 & 2W \end{pmatrix}`$, cu $`W = \sum_i w_i > 0`$. După **criteriul lui Sylvester**, $`\Delta_1 = 2W > 0`$ și $`\Delta_2 = 4W^2 > 0`$, deci $`H`$ e pozitiv definită și punctul este un **minim global**.
* **Forma matriceală:** $`C = (A^T W A)^{-1} A^T W P`$, unde $`A`$ este matricea de apartenență (care micro-zonă merge la care easybox), $`W`$ matricea diagonală a ponderilor și $`P`$ matricea coordonatelor. Codul verifică că dă exact aceleași centre ca algoritmul.

K-means repetă doi pași: fiecare micro-zonă merge la cel mai apropiat easybox, apoi fiecare easybox **nou** se mută în centrul de greutate al clienților lui. Easybox-urile existente rămân pe loc. Funcția $`J = \sum_i w_i \cdot d_i^2`$ nu crește niciodată de la un pas la altul și a scăzut cu **42%** față de rețeaua de azi. Pornirea se face cu **K-means++**, de 5 ori: o pornire la întâmplare se blochează într-un minim local mai slab.

![Harta amplasării](rezultate/03_harta_amplasare.png)

![Convergența algoritmilor](rezultate/02_convergenta_algoritmi.png)

### Modulul 3 – Câte sertare are fiecare easybox (Lagrange + Erlang B)

1. **Legea lui Little:** numărul mediu de sertare ocupate este $`a = \lambda \cdot T`$ (colete pe zi × timpul mediu până la ridicare, ~14 ore). Numărul de sertare ocupate urmează o lege Poisson($`a`$), cu media și dispersia egale cu $`a`$, deci abaterea standard este $`\sqrt{a}`$.
2. **Formula Erlang B** dă probabilitatea ca un colet să găsească easybox-ul **plin**:
   ```math
   B(c, a) = \frac{a^c / c!}{\sum_{k=0}^{c} a^k / k!}
   ```
   Se calculează stabil prin recurența $`B(0) = 1`$, $`B(s) = \frac{a\,B(s-1)}{s + a\,B(s-1)}`$.
3. **Multiplicatorii lui Lagrange** împart un buget fix de sertare. Scriem $`c_j = a_j + z_j \sqrt{a_j}`$ și minimizăm numărul mediu de colete care nu încap, $`\sum_j \sqrt{a_j}\, G(z_j)`$, cu restricția $`\sum_j c_j = C`$, unde $`G(z) = \varphi(z) - z\,(1 - \Phi(z))`$:
   ```math
   \frac{\partial L}{\partial c_j} = -(1 - \Phi(z_j)) + \mu = 0 \Rightarrow z_j = z^* \text{ pentru toate easybox-urile}
   ```
   Rezultatul este **regula rădăcinii pătrate**: $`c_j = a_j + z^* \sqrt{a_j}`$. Fiecare easybox primește aceeași probabilitate de a nu se umple ($`\Phi(z^*) = 90{,}6\%`$, cu $`z^* = 1{,}32`$). Rezerva crește cu $`\sqrt{a}`$, nu proporțional. Hessiana lui $`L`$ este diagonală, cu elementele $`\varphi(z^*)/\sqrt{a_j} > 0`$, deci soluția este un minim. Restricții practice: un easybox existent cedează cel mult un sfert din module, iar o locație are cel mult 250 de sertare.

Verificare: optimul exact, calculat modul cu modul, dă aceleași 1,90% colete redirecționate ca soluția Lagrange.

![Capacitatea după regula rădăcinii pătrate](rezultate/04_capacitate_lagrange.png)

---

## 4. Rezultate (date simulate)

**Diagnosticul rețelei de azi:** într-o zi obișnuită se redirecționează 0,1% din colete. La Black Friday 2026 procentul urcă la 6,9% (51 de easybox-uri cu risc mare de a se umple). La Black Friday 2027, cu +16% pe an, ar ajunge la **14,9%** dacă nu se schimbă nimic.

**Comparație la același buget (35 de easybox-uri noi × 80 de sertare):**

| Indicator (ziua de vârf, Black Friday 2027) | Azi | Extindere clasică | **Extindere cu AI** |
|---|---:|---:|---:|
| Colete redirecționate în ziua de vârf | 2.784 (14,9%) | 1.072 (5,7%) | **356 (1,9%)** |
| Easybox-uri cu probabilitate de „plin” > 5% | 96 | 61 | **11** |
| Colete redirecționate în tot anul 2027 | 28.021 | 7.426 | **2.174** |
| Timp mediu de mers până la easybox | 4,35 min | 4,35 min | **3,35 min** |
| Gospodării la peste 5 minute de mers | 33,2% | 33,2% | **18,0%** |

*Extinderea clasică* montează de fiecare dată un locker de 80 de sertare lângă easybox-ul cel mai aglomerat. *Extinderea cu AI* folosește modulele 2 și 3.

![Ținta de 2%](rezultate/05_tinta_vs_numar_easybox.png)

![Comparația scenariilor](rezultate/06_comparatie_scenarii.png)

**Ce înseamnă în practică soluția AI** pentru zona pilot (detalii în `rezultate/easybox_noi_AI.csv` și `rezultate/capacitati_recomandate.csv`):

* 35 de easybox-uri noi, cu 3.100 de sertare în total (între 40 și 230 fiecare). Cele mai multe ajung în Berceni (6), Vitan (5) și Titan (5);
* 142 de module de câte 10 sertare se mută de la easybox-urile subutilizate, iar 112 module se adaugă la cele aglomerate;
* 13 easybox-uri existente rămân aproape fără clienți și devin candidate pentru relocare;
* doar redistribuirea modulelor, fără niciun easybox nou, ar reduce deja redirecționările de la 14,9% la 10%.

**Impact economic (ipoteze didactice: 60.000 lei pentru un easybox nou, 1.500 lei pentru mutarea unui modul, 6 lei pentru un colet redirecționat):** ca să atingă ținta de 2%, varianta AI costă **2,31 mil. lei** (35 de easybox-uri + mutarea modulelor), iar varianta clasică **3,9 mil. lei** (65 de easybox-uri). Diferența este de **1,59 mil. lei (−41%)**, iar clienții ajung în plus mai aproape de easybox.

---

## 5. Metode matematice utilizate

* **Algebră liniară:** reprezentare matriceală a datelor ($`447.360 \times 8`$), transpusă, matricea Gram $`G = X^T X / n`$, determinant ($`\det G = 0{,}94 \neq 0`$), inversă, sistemul normal (metoda celor mai mici pătrate), valori proprii (pasul de învățare și condiționarea), matricea distanțelor, forma matriceală a centroizilor $`C = (A^T W A)^{-1} A^T W P`$.
* **Analiză matematică și optimizare:** funcții de mai multe variabile, derivate parțiale, gradient, Hessiana, criteriul lui Sylvester (forme pătratice pozitiv definite), funcții convexe, extreme libere (K-means), extreme condiționate cu multiplicatorii lui Lagrange (sertarele), metoda înjumătățirii intervalului.
* **Probabilități și statistică:** legea Poisson, legea normală ($`\varphi`$, $`\Phi`$), legea lui Little, formula Erlang B, validarea prin MAE, RMSE și $`R^2`$.
* **Inteligență artificială:** învățare supervizată (regresie antrenată prin gradient descent), învățare nesupervizată (K-means ponderat cu K-means++), separarea în date de antrenare și de test, comparația cu un model de bază (naiv).

Algoritmii sunt implementați **de la zero**, doar cu NumPy (fără biblioteci de machine learning), ca să se vadă matematica din spatele lor.

---

## 6. Structura proiectului

```
easybox-smart-network-ai/
├── main.py                  # rulează tot și afișează calculele pas cu pas
├── requirements.txt
├── easybox_ai/
│   ├── config.py            # toate ipotezele și parametrii, într-un singur loc
│   ├── date_simulate.py     # modulul 0: zona pilot, rețeaua de azi, istoricul de colete
│   ├── prognoza.py          # modulul 1: regresie, ecuații normale, gradient descent
│   ├── amplasare.py         # modulul 2: K-means ponderat, verificări (gradient, Hessiană)
│   ├── capacitate.py        # modulul 3: Erlang B, Lagrange, optimul exact
│   ├── scenarii.py          # azi vs. extindere clasică vs. extindere cu AI
│   └── grafice.py           # graficele din rezultate/
├── date/                    # datele simulate (CSV)
├── rezultate/               # grafice PNG, tabele CSV, raport.txt, rezumat.json
│   └── prezentare/          # aceleași grafice, cu text mare, pentru slide-uri
└── docs/
    └── PLAN.md              # planul complet de implementare
```

---

## 7. Cum se rulează

Ai nevoie de Python 3.10 sau mai nou.

1. Instalează bibliotecile necesare:
```bash
pip install -r requirements.txt
```

2. Rulează proiectul:
```bash
python main.py
```

Rularea durează câteva secunde. Pe ecran apar calculele pas cu pas (matricea Gram, determinantul, valorile proprii, Hessiana, multiplicatorul Lagrange etc.), iar în folderul `rezultate/` se salvează 6 grafice, 5 tabele CSV, `raport.txt` și `rezumat.json` cu cifrele cheie (plus graficele cu text mare pentru slide-uri, în `rezultate/prezentare/`). Rezultatele sunt identice la fiecare rulare, pentru că generatorul aleator are o sămânță fixă (`SEED = 2026`). Ipotezele se pot schimba din `easybox_ai/config.py`.

---

## 8. Limitări și pași următori

* **Datele sunt simulate.** Pe date reale, modelul s-ar antrena pe istoricul agregat pe zone (fără date personale) și pe ocuparea reală a fiecărui easybox.
* Presupunem că fiecare client alege **cel mai apropiat** easybox. În realitate, mulți îl aleg lângă serviciu sau lângă supermarket. Un pas următor ar fi un model de alegere.
* Coletele redirecționate încarcă easybox-urile vecine. Efectul nu este inclus în Erlang B.
* Mutarea modulelor trebuie verificată fizic pe teren (spațiu, contract cu partenerul).
* Extinderi posibile: alertă zilnică pentru easybox-urile care se vor umple, timp de păstrare diferit pe locație, modele de prognoză mai puternice (regresie Poisson, gradient boosting).

---

## Surse

* Sameday, [Black Friday 2025: Sameday Group is prepared to process one million parcels per day](https://sameday.ro/news/black-friday-2025-after-deploying-80m-euro-investments-in-the-past-year-sameday-group-is-prepared-to-process-one-million-parcels-per-day/?lang=en) (29.10.2025): ~8.000 de easybox-uri, un locker la 3.500 de locuitori, ~4 minute de mers în București, SAMEDAY Point pentru capacitate suplimentară în zonele cu cerere mare.
* StartupCafe, [Black Friday 2026: Sameday se așteaptă să livreze peste 900.000 de colete într-o zi](https://startupcafe.ro/black-friday-2026-firma-de-curierat-sameday-parte-din-emag-se-asteapta-sa-livreze-peste-900-000-de-colete-in-doar-o-zi-109388) (29.10.2026): ~10 mil. colete (+16%), vârf de peste 925.000 de colete pe zi, volume de peste 2 ori mai mari decât normal, 7 din 10 colete la easybox, peste 7.000 de lockere cu ~485.000 de sertare.
* Sameday, [Condiții de transport prin easybox](https://sameday.ro/restrictions-and-conditions-of-transport-in-easybox/?lang=en): redirecționarea coletului când easybox-ul e plin, păstrare de maximum 36 de ore.
* Sameday, [Întrebări frecvente – livrare la easybox](https://sameday.ro/frequent-questions/easybox-delivery/?lang=en): păstrare de 36 de ore în campania de noiembrie.
* Economica.net, [Sameday pregătește închirierea sertarelor easybox](https://www.economica.net/?p=990410) (11.2026): Rent-a-Box, ~500.000 de sertare, locații cu aproape 250 de sertare.
* Revista Biz, [Sameday depășește pragul de 5.100 easybox-uri](https://www.revistabiz.ro/sameday-depaseste-pragul-de-5-100-easybox-uri-si-inregistreaza-160-milioane-de-colete-livrate-in-lockere/) (2025): peste 1.400 de easybox-uri în București-Ilfov.
* Profit.ro, [Sameday, parte din grupul eMAG, a depășit 5.100 de easybox-uri](https://profit.ro/povesti-cu-profit/foto-sameday-record-national-a-depasit-intr-o-cabana-la-mare-inaltime-pragul-de-5-100-easybox-uri-22016103) (2025).
* Gadget.ro, [România ajunge la o rețea activă de peste 10.000 de lockere](https://gadget.ro/?p=372905) (date eAWB, sfârșitul lui 2025): 60% dintre ele sunt lockere Sameday.
