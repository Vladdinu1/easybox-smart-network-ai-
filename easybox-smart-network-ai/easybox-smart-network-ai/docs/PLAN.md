# Planul de implementare: Easybox Smart Network AI

Studiu de caz: **Sameday** (grupul eMAG), rețeaua de lockere **easybox**.
Proiect academic, ASE București, CSIE, Matematică (Anul I). Cifrele din simulare sunt didactice. Cifrele despre Sameday provin din surse publice, listate în [README](../README.md#surse).

---

## 1. Rezumat

Sameday livrează aproximativ 7 din 10 colete la easybox, iar la Black Friday volumul este de peste 2 ori mai mare decât într-o perioadă obișnuită. Numărul de sertare al unui easybox este fix, așa că în zonele aglomerate easybox-urile se umplu și coletele sunt redirecționate.

Propunem un sistem AI care, o dată pe an, înainte de vârf:

1. **prognozează** câte colete va primi fiecare zonă în ziua de vârf (regresie);
2. **alege** locurile pentru easybox-urile noi acolo unde lipsește acoperirea (K-means);
3. **împarte** sertarele între locații după regula rădăcinii pătrate (multiplicatorii lui Lagrange), inclusiv mutând module de la easybox-urile subutilizate.

În simularea pe o zonă pilot din București (165 de easybox-uri), sistemul atinge ținta de **max. 2% colete redirecționate** la Black Friday 2027 cu **35 de easybox-uri noi, față de 65** cu metoda clasică. Asta înseamnă o investiție cu **~41% mai mică** (2,31 față de 3,9 mil. lei). Timpul mediu de mers până la easybox scade de la 4,4 la 3,3 minute.

---

## 2. Firma

| | |
|---|---|
| **Companie** | Sameday, curier din grupul eMAG; a introdus livrarea la easybox în România |
| **Rețea (2026)** | peste 7.000 de easybox-uri, ~485.000 de sertare (+31% într-un an), un locker la ~3.000 de locuitori |
| **București** | peste 1.400 de easybox-uri în București-Ilfov (2025); ~4 minute de mers în medie până la cel mai apropiat |
| **Black Friday 2026** | ~10 mil. colete în campanie (+16%), vârf de peste 925.000 de colete pe zi, 7 din 10 colete la easybox |
| **Investiții** | ~300 mil. lei în 2026, din care ~30% în tehnologie |

---

## 3. Problema

**Simptome**

* La vârf, easybox-urile din zonele aglomerate se umplu. Coletul este redirecționat către alt easybox din apropiere sau către un SAMEDAY Point, iar clientul este anunțat.
* Sameday compensează cu măsuri operaționale: o perioadă de păstrare unică de 36 de ore în campania din noiembrie și extinderea rețelei SAMEDAY Point pentru capacitate suplimentară în zonele cu cerere mare.
* Cererea pentru sertare crește și din alte direcții: creșterea anuală (+16%) și noul serviciu Rent-a-Box (închirierea sertarelor).

**Cauze (ipotezele proiectului)**

1. **Capacitatea e planificată după zilele obișnuite**, nu după vârf. Un easybox care e pe jumătate gol în octombrie poate fi plin în noiembrie.
2. **Locurile noi depind de disponibilitatea partenerilor**, nu de un calcul al acoperirii.
3. **Reacția vine după problemă:** se adaugă un locker lângă cel care s-a umplut, deci capacitatea crește doar acolo și în pași mari (80 de sertare odată).
4. **Capacitatea nu se mută:** modulele rămân unde au fost montate, chiar dacă cererea s-a mutat.

**Costul problemei (simulare, zona pilot)**

| | Zi obișnuită | Black Friday 2026 | Black Friday 2027 (fără schimbări) |
|---|---:|---:|---:|
| Colete redirecționate | 0,1% | 6,9% | **14,9%** |
| Easybox-uri cu risc > 5% de a fi pline | 0 din 165 | 51 din 165 | **96 din 165** |

Pe tot anul 2027 ar fi ~28.000 de colete redirecționate doar în zona pilot. Fiecare înseamnă un drum în plus pentru curier și o experiență mai proastă pentru client.

---

## 4. Obiective și indicatori (KPI)

| Indicator | Azi (simulare) | Țintă Black Friday 2027 |
|---|---:|---:|
| Colete redirecționate în ziua de vârf | 14,9% | **≤ 2%** |
| Easybox-uri cu probabilitate de „plin” > 5% la vârf | 96 | ≤ 15 |
| Eroarea prognozei pe totalul zilnic (zile obișnuite / campanie) | – | ≤ 5% / ≤ 10% |
| Timp mediu de mers până la easybox | 4,4 min | ≤ 3,5 min |
| Gospodării la peste 5 minute de mers | 33% | ≤ 20% |
| Investiție pentru atingerea țintei | – | sub varianta clasică |

---

## 5. Soluția

| Modul | Ce face | Metoda | Date necesare |
|---|---|---|---|
| **1. Prognoza cererii** | colete pe zonă și zi, inclusiv în ziua de vârf | regresie liniară pe ln(colete), ecuații normale + gradient descent | istoricul de colete agregat pe zone; calendarul campaniilor; număr de gospodării |
| **2. Amplasare** | unde se pun easybox-urile noi | K-means ponderat cu cererea prognozată (easybox-urile existente rămân fixe), K-means++ | coordonatele easybox-urilor; prognoza pe zone |
| **3. Capacitate** | câte sertare are fiecare locație, ce module se mută | legea lui Little, Erlang B, multiplicatorii lui Lagrange (regula rădăcinii pătrate) | timpul mediu până la ridicare; capacitatea actuală; bugetul de sertare |

**Ce primește echipa de operațiuni:** o listă cu locațiile ideale pentru easybox-urile noi (`easybox_noi_AI.csv`), numărul recomandat de sertare pentru fiecare easybox (`capacitati_recomandate.csv`), modulele de mutat și easybox-urile candidate pentru relocare.

---

## 6. Ce schimbăm

### În procese

| | Azi | După |
|---|---|---|
| Când se planifică | continuu, reactiv | **anual**, în ianuarie–aprilie, pentru vârful din noiembrie |
| Pe ce se bazează | cererea observată | **cererea prognozată** pentru ziua de vârf |
| Unde apar easybox-uri noi | unde se găsește partener / lângă cele pline | în **zonele fără acoperire**, apoi se caută partener în raza de 150–300 m |
| Capacitatea | mărimi standard, fixe | **calculată pe locație**; modulele se mută vara, în extrasezon |
| Ținta | nedefinită | **max. 2% colete redirecționate la vârf** |

### În organizare

* Un rol nou, **planificator de capacitate**, deține modelul și raportul anual.
* Contractele cu partenerii permit **adăugarea și mutarea modulelor**.
* Un tablou de bord lunar arată ocuparea fiecărui easybox și alertele pentru cele care se apropie de limită.

---

## 7. Etapele implementării (pentru Black Friday 2027)

| Etapa | Perioada | Ce se face | Rezultat |
|---|---|---|---|
| **0. Pregătire** | ianuarie 2027 | echipa, acces la date agregate, evaluarea de impact GDPR, definirea KPI | date gata de folosit |
| **1. Modelul de prognoză** | februarie – martie | antrenare pe istoricul 2025–2026; test pe Black Friday 2026 (date pe care modelul nu le vede) | eroare ≤ 5% pe zilele obișnuite |
| **2. Planul pentru zona pilot** | aprilie | K-means + Lagrange; validarea locațiilor pe teren; negocieri cu partenerii | lista finală de locații și module |
| **3. Implementare în zona pilot** | mai – august | montarea easybox-urilor noi; mutarea modulelor în iulie–august, când cererea e mai mică | rețea reconfigurată |
| **4. Verificare și decizie** | septembrie – octombrie | comparație între zona pilot și o zonă de control asemănătoare; test de stres (+20% cerere) | decizia de extindere |
| **5. Black Friday 2027** | noiembrie | monitorizare zilnică a ocupării și a redirecționărilor; SAMEDAY Point ca rezervă | KPI măsurați la vârf |
| **6. Recalibrare** | decembrie | retrospectivă, reantrenarea modelului cu datele noi | planul pentru 2028 |

Dacă pilotul atinge ținta, metoda se extinde la tot Bucureștiul-Ilfov (peste 1.400 de easybox-uri) și apoi la marile orașe.

---

## 8. Echipa și resursele

* **Responsabil de produs** din operațiuni easybox: decide și prioritizează;
* **1–2 analiști de date / data scientists**: modelele, rapoartele;
* **analist GIS**: hărți, validarea locațiilor;
* **echipa de parteneriate**: găsește locațiile reale;
* **tehnicieni**: montaj și mutarea modulelor;
* **juridic / protecția datelor**: GDPR și contracte.

Tehnologia este simplă: Python (NumPy, Matplotlib), un depozit de date cu istoricul agregat și un tablou de bord. Prototipul din acest proiect rulează în câteva secunde pe un laptop.

---

## 9. Buget și impact (simulare, zona pilot)

| | Extindere clasică | Extindere cu AI |
|---|---:|---:|
| Easybox-uri noi necesare pentru ținta de 2% | 65 | **35** |
| Module mutate | – | 142 |
| Investiție | 3.900.000 lei | **2.313.000 lei** |
| Colete redirecționate în ziua de vârf (la 35 de easybox-uri noi) | 5,7% | **1,9%** |
| Timp mediu de mers | 4,35 min | **3,35 min** |

*Ipoteze didactice:* 60.000 lei pentru un easybox nou (80 de sertare), 1.500 lei pentru mutarea unui modul de 10 sertare, 6 lei pentru fiecare colet redirecționat. Costurile echipei nu sunt incluse. Pe tot anul 2027, coletele redirecționate scad de la ~28.000 (azi) la ~2.200 (AI), față de ~7.400 cu extinderea clasică.

---

## 10. Riscuri și măsuri

| Risc | Măsură |
|---|---|
| Datele reale sunt incomplete sau au erori | agregare pe zone, verificări automate, comparație cu totalurile din facturare |
| Locul ideal nu are partener | lista de locații candidate în raza de 150–300 m; se reface calculul cu locațiile disponibile |
| Mutarea modulelor nu e posibilă tehnic sau contractual | se folosesc doar module noi; investiția crește, dar ordinea priorităților rămâne |
| Clienții nu aleg cel mai apropiat easybox | model de alegere calibrat pe datele reale (easybox-urile favorite din aplicație) |
| Black Friday mai mare decât prognoza | test de stres cu +20% cerere; SAMEDAY Point ca rezervă; timp de păstrare redus temporar |
| Coletele redirecționate încarcă vecinii | monitorizare zilnică; extinderea modelului cu efectul de redirecționare |

---

## 11. Etică și protecția datelor

* Modelul folosește **doar date agregate** pe micro-zone (număr de colete), fără nume, adrese sau istoricul cumpărăturilor unei persoane.
* Deciziile sunt **explicabile**: fiecare recomandare are o formulă în spate (centru de greutate, regula rădăcinii pătrate), nu o „cutie neagră”.
* Soluția **îmbunătățește accesul în cartierele periferice** (Berceni, Titan, Pantelimon), unde azi sunt cele mai multe gospodării la peste 5 minute de mers.

---

## 12. Cum măsurăm succesul

Comparăm **zona pilot** cu o **zonă de control** asemănătoare, unde nu se schimbă nimic, în aceleași zile:

* procentul de colete redirecționate la vârf (indicatorul principal);
* numărul de easybox-uri pline, pe zi;
* reclamațiile de tip „easybox plin”;
* timpul mediu de mers și numărul de clienți noi care aleg easybox.

Dacă diferența se confirmă, metoda devine procesul standard de planificare anuală a rețelei easybox.
