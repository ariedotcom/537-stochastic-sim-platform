# Specification: Stochastic Simulation Platform

**Course:** Software Project, BIOEN 537 · **Team:** Angela Wei, Arie Lin-Goldstein · **Version 3** (20 Nov 2026)

## 1\. What the platform does (user's view)

A biologist opens a web link, enters a reaction model (by filling in a form or by typing model text), and presses Run. The platform:

- provides a form (GUI) for entering reactions, participating species, initial amounts, and rate constants, and converts the form into the model language of Section 2, so all simulation code reads the same text format;
- checks the model and reports all errors in plain language, with line numbers, plus warnings for symbols that are given a value but never used;
- simulates one stochastic run (Gillespie direct method), plots chosen species as step functions, and saves the run as CSV;
- runs $N$ simulations, puts them on a regular time grid, and plots the mean $\pm 1$ SD of every species (optionally overlaying individual runs), with CSV output;
- exports the model as Antimony text and as SBML Level 3 Version 2;
- supports events that change a species count or rate constant at a fixed time, or when a species first exceeds a threshold;
- runs validation tests V1–V5 from a Validation tab.

**Input example (model text).** This is the example model used throughout this document:

```
# Reactions
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
# Initial amounts (molecule counts)
A = 100
B = 50
C = 0
D = 0
X = 10
# Rate constants
k1 = 0.001
k2 = 0.1
k3 = 0.0005
k4 = 2
k5 = 0.05
k6 = 0.2
```

**Input example (form).** The same model entered in the form: a reaction row with name `J1`, reactants `A + B`, products `C`, rate constant `k1`; a species row `X`, initial amount `10`, *fixed amount (boundary)* checked; a rate-constant row `k1`, value `0.001`; and so on. The form generates exactly the text above without the three comment lines.

**Form output rules.** The generated text has no comments and contains, in this order: reactions (one per row, named only if a name was given), species amounts, rate constants, events. Species and rate constants are listed in order of first appearance in the reactions, followed by any rows added by hand. Species amounts are written as integers. Rate constants are written as `repr(float(value))` with a trailing `.0` removed (e.g. `2`, `0.001`, `0.0005`, `1e-05`).

**Output examples.** Single run: `time,A,B,C,D,X` header, then one row per firing (plus the initial state at $t=0$ and one row per event group), e.g. `0.0213,99,49,1,0,10`. Ensemble: `time,A_mean,A_sd,B_mean,B_sd,…`, one row per grid point.

**Out of scope:** expressions or non-mass-action rate laws, compartments (beyond the single default compartment written on export), units, concentrations, reversible-reaction syntax, more than two reactant molecules, other stochastic methods (tau-leaping, next-reaction), event delays or priorities, event conditions other than `>`, events that fire more than once, full Antimony input.

## 2\. Model language

```
model       = { line NEWLINE }
line        = [ statement ] [ "#" { any character } ]
statement   = reaction | assignment | event
reaction    = [ ident ":" ] side "->" side ";" ident
side        = [ term { "+" term } ]
term        = [ posint ] [ "$" ] ident
assignment  = ident "=" number
event       = "at" trigger ":" eventassign { "," eventassign }
trigger     = "time" ">" number  |  ident ">" number
eventassign = ident "=" ( number | ident )
ident       = (letter | "_") { letter | digit | "_" }   (not "at" or "time")
posint      = integer >= 1
number      = [ "-" ] ( decimal | scientific ), e.g. 2, 0.05, 1e-3, -5
```

**Rules.** One statement per line; blank lines and comments (from `#` to end of line) are ignored. Line numbers count every physical line, starting at 1.

*Reactions.* Identifiers in a reaction's sides are species; the identifier after `;` is a rate constant; using one name as both is an error. A species that appears more than once on one side is combined (`A + A` is `2 A`, with propensity as for `2 A`). The total reactant stoichiometry, including `$` species, must be $\leq 2$ (so `A + B`, `2 A`, `A + A`, `A`, or nothing). A species marked `$` is a boundary species: it appears in propensities but its count never changes. A species marked `$` anywhere is a boundary species everywhere (as in Antimony). An unnamed reaction at position $i$ among all reactions is named `Ji`; duplicate names are errors.

*Values.* Every species needs an initial amount that is a whole number $\geq 0$ and every rate constant a value $\geq 0$; otherwise the error names the symbol. A species amount may be written in any number form whose value is whole (`100`, `100.0`, `1e2` all mean 100); a non-whole value is an error with its line number. A negative value is an error with its line number ("must be ≥ 0"). Assigning a value twice is an error. A symbol that is given a value but appears in no reaction produces a warning and is otherwise ignored.

*Events.* Event triggers must reference a species. Event targets must be species or rate constants. An identifier on the right-hand side of an event assignment must be a species or a rate constant. If the target is a rate constant, the right-hand side may be a number $\geq 0$, a species, or a rate constant. If the target is a species, the right-hand side must be a whole number $\geq 0$ or a species; a rate constant is not allowed. These checks are made when the model is read.

*Errors.* Any other line produces `Syntax error on line n`. The checker reports all errors, not just the first. A line with a syntax error adds no symbols to the model. A line that parses but breaks a rule (for example, too many reactant molecules) still adds its symbols. Missing-value errors name the symbol and have no line number.

## 3\. Gillespie direct method

**State.** A count vector $\mathbf{x}$, time $t=0$, and a random number generator created from the seed. The initial state is recorded at $t=0$.

**Propensities.** All rate laws are mass action. For a reaction with rate constant $k$, where $A$ and $B$ are the current counts of the reactant species (boundary species use their fixed count):

| Reaction form | Propensity $a_j(\mathbf{x})$ |
| :---- | :---- |
| `-> ...` (no reactants) | $k$ |
| `A -> ...` | $k\cdot A$ |
| `A + B -> ...` | $k\cdot A\cdot B$ |
| `2 A -> ...` (or `A + A`) | $k \cdot \dfrac{A(A-1)}{2}$ |

**Step 1\.** Compute every propensity $a_j(\mathbf{x})$ from the table, and the total
$$a_0 = \sum_{j} a_j(\mathbf{x}).$$

**Step 2\.** If ${a}_{0}=0$ and no fixed-time event is pending, stop. If ${a}_{0}=0$ and a fixed-time event is pending, go directly to §3.1 with $\tau = \infty$; no random numbers are drawn.

**Step 3\.** Draw two random numbers ${r}_{1}$ and ${r}_{2}$, each uniformly distributed on $[0,1)$, always in this order.

${r}_{1}$ decides **when** the next reaction fires:

$$\tau =-\frac{\ln (1-{r}_{1})}{{a}_{0}}.$$

This turns a uniform random number into an exponentially distributed waiting time with rate ${a}_{0}$. Using $1-{r}_{1}$, which lies in $(0,1]$, avoids $\ln 0$.

${r}_{2}$ decides **which** reaction fires: reaction $j$ is the smallest index satisfying

$$\sum_{i=1}^{j} a_i > r_2 \, a_0.$$

Reaction $j$ is therefore chosen with probability ${a}_{j}/{a}_{0}$, and a reaction with zero propensity is never chosen.

**Step 4\.** If $t + \tau > t_{\text{end}}$, stop. Otherwise update
$$t \leftarrow t + \tau, \qquad \mathbf{x} \leftarrow \mathbf{x} + \boldsymbol{\nu}_j,$$
where $\boldsymbol{\nu}_j$ is column $j$ of the stoichiometry matrix (boundary-species rows are zero). Record $(t, \mathbf{x})$ and return to Step 1\.

### 3.1 Events

A fixed-time event `at time > T` fires at $t=T$. After Step 3 (or Step 2 when ${a}_{0}=0$), let $T$ be the earliest unfired event time. If $T<t+\tau$ and $T \le t_{\text{end}}$, set $t\leftarrow T$, apply the event group described below, discard $\tau$ and $j$, and return to Step 1\. If ${a}_{0}=0$ and $T > t_{\text{end}}$, stop.

State-triggered events (`at A > c`) are checked at $t=0$, after every firing, and after every event group. If the condition is true and the event has not yet fired, it is applied at the current $t$.

**Event groups.** The events due at one moment form a group: either all unfired fixed-time events with the same $T$, or all unfired state-triggered events whose condition is true at that check. For a group:

1. evaluate the right-hand sides of every assignment in every event of the group, using the state before any of them is applied;
2. apply the assignments in file order;
3. mark each event in the group as fired (each event fires once);
4. append one row $(t, \mathbf{x})$ to the record.

After a group, state-triggered events are checked again. Any that are now true form the next group, which is applied at the same $t$ and gets its own row. Rows are always appended, so two or more rows can share a time.

## 4\. Time grid and ensemble statistics

The grid is

$$t_j = j \, \Delta t, \qquad j = 0, 1, \dots, M, \qquad M = \left\lfloor t_{\text{end}} / \Delta t \right\rfloor.$$
For a run with recorded times $s_0 = 0 \le s_1 \le \dots \le s_K$ (times are equal only for event rows), the value at ${t}_{j}$ is the state in the last row at or before ${t}_{j}$:
$$x(t_j) = x(s_i), \qquad i = \max\{\, i : s_i \le t_j \,\},$$

computed with `numpy.searchsorted(..., side="right") - 1`. A firing or event exactly at ${t}_{j}$ is included; when several rows share that time, the last one is used. A run that stops early holds its last state. Each run is gridded as soon as it finishes.

For each species, the ensemble mean and sample standard deviation over $N$ runs at each grid point are

$$\bar{x}(t_j) = \frac{1}{N} \sum_{n=1}^{N} x_n(t_j), \qquad s(t_j) = \sqrt{\frac{1}{N-1} \sum_{n=1}^{N} \left( x_n(t_j) - \bar{x}(t_j) \right)^2 },$$

so $N\geq 2$ is required. Both are accumulated run by run with Welford's online algorithm, so memory does not grow with $N$. The final value of every run is kept for the V1 histogram, and the first $\min(N,100)$ gridded runs are kept for overlays.

**Seeds.** A single run uses `numpy.random.default_rng(seed)`. Ensemble run $n$ uses the $n$\-th child of `SeedSequence(seed).spawn(N)`, giving independent, reproducible streams. If no seed is entered, one is generated and displayed so the run can be repeated.

## 5\. User interface and how to run

The app is a single Streamlit page with five tabs. Every input has a default value and a help tooltip, and no code is shown to the user unless requested.

1. **Model:** two ways to enter a model.

   - *Form (GUI).* A reactions table, one reaction per row, with columns for name (optional), reactants (typed as text, e.g. `2 A` or `A + B`, or left blank), products (same format), and rate constant name. A species table with initial amount and a *fixed amount (boundary)* checkbox. A rate-constants table with values. Species and rate constants typed into reactions are added to their tables automatically. An events table, one event per row, with the condition (e.g. `time > 20` or `A > 150`) and the assignments (e.g. `A = 0`). A *Generate model text* button writes the equivalent model-language text into the text box, following the form output rules in §1. Changes flow from form to text only; edits made in the text box do not update the form.
   - *Text.* A text box pre-filled with the example model, plus file upload (.txt/.ant). Uploaded files must use our model language (§2); full Antimony is not accepted.

   A *Check model* button parses the text box and shows species and initial counts, reactions with propensities, and the stoichiometry matrix, plus any warnings; or all errors, each giving the line (where there is one) and symbol.

2. **Single run:** end time, seed, Run. A species multiselect drives a Plotly step plot (`line_shape="hv"`). Download CSV.

3. **Ensemble:** $N$, $\Delta t$, end time, seed, Run with a progress bar. Mean lines with shaded $\pm 1$ SD bands; an overlay toggle with a slider for the number of runs. Download CSV.

4. **Validation:** one button per test V1–V5, each showing figures, statistics, and PASS/FAIL.

5. **Export:** download Antimony (.ant) and SBML (.xml), with the libsbml validation report shown.

**Running it:** open the public Streamlit Community Cloud link; nothing to install. To run locally: install Python 3.11, then `pip install -r requirements.txt` and `streamlit run app.py`. Tests: `pytest`.

## 6\. Validation plan

**V1 model.** Used by V1, V4, V5, M9 and M13:

```
J1: -> A; k1
J2: A -> ; k2
A = 0
k1 = 10
k2 = 0.1
```

**Agreement criterion** (used by V2, V4). Compare two ensembles with means ${m}_{1},{m}_{2}$, standard deviations ${s}_{1},{s}_{2}$ and run counts ${N}_{1},{N}_{2}$. At each grid point with $t>0$:

$$z_{\text{mean}} = \frac{m_1 - m_2}{\sqrt{\dfrac{s_1^2}{N_1} + \dfrac{s_2^2}{N_2}}}, \qquad z_{\text{SD}} = \frac{s_1 - s_2}{\sqrt{\dfrac{s_1^2}{2(N_1 - 1)} + \dfrac{s_2^2}{2(N_2 - 1)}}}.$$
The test passes if $\ge 95\%$ of points have $|z|<2$ and no point has $|z|>4$. **Zero denominators:** where a denominator is 0 (for example, a boundary species, or a time at which every run has the same count), the point is skipped if the two values being compared are equal and counts as a failure if they differ. The percentage is computed over the points that are not skipped. These are approximations: grid points are correlated, and the SD standard error assumes near-normal data.

**V1 Steady-state spread.** V1 model, $t_{\text{end}} = 200$, 1000 runs. Plot a histogram of final $A$ with the Poisson(100) distribution overlaid. Pass:
$$\left| \frac{\text{var}}{\text{mean}} - 1 \right| < 3\sqrt{\frac{2}{999}} \approx 0.13, \qquad |\text{mean} - 100| < 0.95 \;(3 \text{ SE}).$$
A deviation of a few percent in var/mean is expected, since one standard error at $N=1000$ is about $4.5\%$.

**V2 Agreement with Tellurium.** Model (six reactions, including a boundary species):

```
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
A = 100; B = 50; C = 0; D = 0; X = 10
k1 = 0.001; k2 = 0.1; k3 = 0.0005; k4 = 2; k5 = 0.05; k6 = 0.2
```

(Initial values are shown on two lines here to save space; in a model file each assignment goes on its own line.) Settings: $t_{\text{end}} = 50$, $\Delta t=0.5$, 500 runs in each simulator. Our Antimony export is loaded with `te.loada`; the script `tellurium_reference.py` runs `r.reset(); r.gillespie(0, 50, 101)` 500 times and writes gridded means and SDs. The Validation tab compares the two using the criterion above. It calls Tellurium directly if installed; otherwise the user uploads the script's CSV.

**V3 Seed test.** Seed 42 twice gives byte-identical single-run and ensemble CSVs; seeds 42 and 43 give different ones.

**V4 Null event.** V1 model, $t_{\text{end}} = 50$, $N=1000$, with 49 generated events `at time > k: k1 = k1` ($k = 1, \dots, 49$), compared against the same model without events using an independent seed. Must pass the criterion.

**V5 Event correctness.** V1 model plus `at time > 20: A = 0`, $N=1000$, $t_{\text{end}} = 60$. The ODE solution is
$$A(t) = \begin{cases} 100\left(1 - e^{-0.1 t}\right), & t < 20, \\ 100\left(1 - e^{-0.1 (t - 20)}\right), & t \ge 20. \end{cases}$$
Pass: every run has $A=0$ at $t=20$, and the mean lies within 2 SE ($s/\sqrt{N}$) of the ODE at $\ge 95\%$ of points. Points where SE $= 0$ follow the zero-denominator rule above (at $t=20$, mean and ODE are both 0, so the point is skipped; the every-run check covers it). Because this model is linear, its mean follows the ODE exactly, so any systematic gap is a bug.

### 6.1 Known differences in exported models

The Antimony and SBML exports are meant for loading into other tools (V2, M11, M12). For models with events, the exported model does not behave exactly like our simulator, and we document this rather than work around it:

- **Repeat firing.** Our events fire once. In SBML, an event fires every time its trigger changes from false to true, so an exported state-triggered event (e.g. `at A > 150`) can fire again if $A$ drops below the threshold and rises above it again. Fixed-time events (`time > T`) are not affected, since time only increases.
- **Triggers already true at $t=0$.** Our state-triggered events fire at $t=0$ if their condition is already true. In SBML this depends on the trigger's `initialValue` attribute. The default used by the Antimony converter is not yet confirmed; it is checked at M11 and recorded here.
- **Compartment.** SBML Level 3 requires every species to sit in a compartment, so the export adds one compartment named `default_compartment` with size 1. Species use `hasOnlySubstanceUnits="true"`, so rate laws refer to amounts (molecule counts), not concentrations.

## 7\. Language, framework and libraries

We use Python 3.11. Both team members know Python, the reference tools (Tellurium, libsbml) are Python, and numpy keeps the propensity and statistics code short enough to read line by line. Streamlit turns a Python script into a browser app with buttons, sliders and download links, and Streamlit Community Cloud hosts it free, so a biologist only needs a link. Allowed libraries: numpy, pandas, plotly, streamlit, python-libsbml, pytest, scipy (validation statistics only), and tellurium (validation only). No library that performs stochastic simulation may be used.

## 8\. Who does what

**Team (Angela and Arie):** approve the specification; for every milestone, run the acceptance test and read the code, without moving on until both can explain it; run the Tellurium references; commit the code to the team's GitHub repository; write the final report.

**AI assistant:** drafts the specification; writes code and tests one milestone at a time, delivered as files in the repository layout for the team to commit; comments the code so each step can be followed when read; explains any code on request; flags uncertainty instead of guessing.

## 9\. Milestones

Each milestone builds on the previous one and ends in a test we can run in a few minutes. Statistical tests use a fixed seed written into the test, so they give the same result every time.

**M1 Model-entry form (GUI).** In: reactions, species, rate constants and events entered in the form. Out: model-language text in the text box. Accept: entering reaction `J1` (reactants `A + B`, products `C`, constant `k1`), an unnamed reaction (reactants `X`, products `A`, constant `k6`), $A=100$, $B=50$, $C=0$, $X=10$ with *boundary* checked, ${k}_{1}=0.001$, ${k}_{6}=0.2$, and event `time > 20` / `A = 0` generates exactly:

```
J1: A + B -> C; k1
$X -> A; k6
A = 100
B = 50
C = 0
X = 10
k1 = 0.001
k6 = 0.2
at time > 20: A = 0
```

Species A, B, C and X appear in the species table, and rate constants k1 and k6 in the rate-constant table, automatically after the reactions are typed. Entering $A$ as `1e2` and ${k}_{1}$ as `1e-3` gives the same text. Editing the text box afterward does not change the form.

**M2 Parse reactions.** In: model text. Out: reactions (name, reactants, products, rate constant). Accept: the example model in §1 gives 6 reactions named J1–J6; J3 has reactants {A: 2}; X is a boundary species; `A + A -> D; k3` gives reactants {A: 2}.

**M3 Parse values, events and errors.** Event syntax and its checks (§2) are parsed here; the engine applies events from M13 on. Until then, running a model that contains events shows a warning that events are not applied yet, and the run ignores them. Accept:

- the example model loads;
- deleting `k2 = 0.1` gives "Missing value for k2";
- `J1: A + 2 B -> C` is rejected as too many reactant molecules, with its line number;
- `A => B; k` gives a syntax error with its line number;
- `A = 1e2` loads as 100; `A = 100.5` and `A = -5` are each rejected with their line number;
- an assigned but unused symbol (e.g. `k7 = 1`) gives a warning, and the model still loads;
- the text generated in M1, including its event, parses without error;
- the three broken inputs below report exactly the errors listed.

*Input A* (a syntax-error line adds no symbols):
```
J1: A -> B; k1
J2: B => C; k2
A = 10
B = 0
k1 = 1
```
Expected: `Syntax error on line 2`, and nothing else.

*Input B* (all errors are reported together):
```
J1: A + B -> C; k1
J1: C -> A; A
A = 10
A = 5
B = 0
k1 = 1
```
Expected: duplicate reaction name `J1` (line 2); `A` used as both a species and a rate constant (line 2); `A` given a value twice (line 4); missing value for `C`.

*Input C* (reaction and event rules):
```
J1: 2 A + B -> C; k1
at time < 5: A = 0
at A > 3: A = 0.5
```
Expected: too many reactant molecules (line 1); syntax error (line 2); species set to a non-whole value (line 3); missing values for `A`, `B`, `C` and `k1`.

**M4 Stoichiometry and propensities.** Accept: for `J1: A + B -> 2 C`, column J1 is $[-1,-1,+2]$; row X is all zeros; at the example model's initial state, $a=(J1:5.0,\ J2:0,\ J3:2.475,\ J4:2,\ J5:0,\ J6:2.0)$.

**M5 Single Gillespie run (engine).** All tests use $t_{\text{end}} = 100$. Accept: for models without events, times strictly increase and stay $\le t_{\text{end}}$; counts are never negative; X is constant. *Branching (tests ${r}_{2}$):* $A=1$, `A -> B; 1`, `A -> C; 3`, 4000 runs gives a fraction ending in B of $0.25\pm 0.021$. *Waiting time (tests ${r}_{1}$):* $A=1$, `A -> ; 0.5`, 2000 runs gives a mean firing time of $2.0\pm 0.13$.

**M6 Step plot and CSV** (Week 5 check-off). Accept: with $A=3$ and `A -> ; 1`, the plot shows three flat-then-drop steps, and the CSV has header `time,A` and 4 rows.

**M7 Grid sampling.** Accept: a hand-made run with times $[0,0.5,1.7]$ and $A=[5,4,3]$, gridded with $\Delta t=1$ and $t_{\text{end}} = 2$, gives $[5,4,3]$; a firing exactly at $t=1.0$ counts at grid point $t=1$; with two rows at the same time, the later row is used.

**M8 Ensemble statistics and seeds.** Accept: Welford mean and SD match `numpy.mean` / `numpy.std(ddof=1)` within $10^{-9}$ on a random $500\times 101$ array; `A -> ; 0.1` with $A=1000$, $N=500$, $t_{\text{end}} = 50$ and $\Delta t = 0.5$ has its mean within 3 SE of $1000\,e^{-0.1 t}$ at $\ge 95\%$ of points; the same seed gives an identical ensemble CSV.

**M9 Ensemble interface** (Week 6 check-off). Accept: the mean $\pm$ SD band plot and overlay toggle work; the CSV header matches §1; $N=10,000$ on the V1 model finishes with a progress bar (record the time).

**M10 V1 and V3 run from the Validation tab.** Accept: pressing the V1 and V3 buttons in the Validation tab runs each test inside the platform, shows its figures and statistics, and both meet the §6 criteria (PASS).

**M11 Antimony export and V2.** Accept: the export contains `J3: 2 A -> D; k3*A*(A-1)/2` and loads with `te.loada`; on the decay model, `r.gillespie` with a points argument returns step values at the grid times (verify before trusting it); V2 passes. Also check how the exported events' triggers behave at $t=0$ and record the result in §6.1.

**M12 SBML export.** Accept: the file is SBML Level 3 Version 2 with one compartment of size 1; libsbml `checkConsistency()` reports 0 errors; `te.loadSBMLModel` loads the file and `r.gillespie()` runs; species have `hasOnlySubstanceUnits="true"` and initialAmount equal to our counts; boundary species have `boundaryCondition="true"`; rate constants set by events have `constant="false"`.

**M13 Fixed-time events.** The engine now applies events (§3.1), and the M3 warning is removed. Accept: `at time > 20: A = 0` parses and `at time < 20: A = 0` is rejected with its line number; in the V1 model with this event, every run's CSV has an event row at $t=20$ with $A=0$. *Simultaneous events:* the V1 model plus `J3: B -> ; k3`, $B=0$, $k_3=0$, and the two events `at time > 5: A = 0` and `at time > 5: B = A`. In every run, the row at $t=5$ has $A=0$ and $B$ equal to $A$ in the row before it, confirming that right-hand sides are evaluated before any assignment.

**M14 V4 and V5 run from the Validation tab.** Accept: pressing the V4 and V5 buttons in the Validation tab runs each test inside the platform, shows its figures and statistics, and both meet the §6 criteria (PASS).

**M15 State-triggered events** (Week 8 check-off). Accept: with `J1: -> A; k1`, ${k}_{1}=10$, $A=0$ and `at A > 150: k1 = 0`, every run ends with exactly $A=151$; the SBML export of this model validates.

**M16 Usability and deployment** (Week 9 code freeze). Accept: the app is live at a public link; someone with no programming experience enters a model in the form, runs it, plots, runs an ensemble, and downloads both CSVs without help; an empty model, a missing value, a species that is never produced, and $N=10,000$ all behave sensibly.
