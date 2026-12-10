# Stochastic Simulation Platform

BIOEN 537 term project (Angela Wei, Arie Lin-Goldstein). A Streamlit web app
that simulates mass-action reaction models with the Gillespie direct method.
The full specification is in `docs/specification_v3.md`.

**Public app:** https://welchescheeses-stochastic-sim-platform.streamlit.app/

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `pytest` (from the repository's top folder). The slower
many-seed hand checks are in `checks/` (see `docs/acceptance/`).

## Repository layout

Files marked *(later)* do not exist yet; they show where each milestone's
code will go.

```
app.py                     Streamlit entry point: page title and the tabs
                           (Simulate, Validation, Export)
requirements.txt           libraries used so far (grows by milestone)
pytest.ini                 lets tests import the stochsim package
.streamlit/config.toml     app settings (hides the developer menu and shortcuts)
stochsim/                  core code, no Streamlit, all testable with pytest
    examples.py            example models quoted from the spec
    form.py                M1   form tables -> model text
    parser.py              M2   model text -> reactions
    checker.py             M3   values, events, all errors and warnings
    model.py               M4   stoichiometry matrix, propensities
    gillespie.py           M5   single run (Gillespie direct method)
                           M6   firing cap: 1,000,000 per run (team decision)
                           M13  fixed-time events; M15 state-triggered events
    grid.py                M7   time-grid sampling
    ensemble.py            M8   N runs, Welford mean and SD, seeds;
                                 M9 grid limit 10,001 points (team decision)
    export_antimony.py     M11  Antimony export
    export_sbml.py         M12  SBML Level 3 Version 2 export, libsbml check
    validation.py          M10  tests V1 and V3; M11 V2 and the agreement criterion;
                                 M14 V4 and V5
    seeds.py               M6   seed box: read or generate a seed
    csv_output.py          M6   single-run CSV; M8 ensemble CSV
    plots.py               M6   step plot (long runs thinned for display);
                                 M9 ensemble mean ± SD band plot, overlays
ui/                        Streamlit code
    simulate_tab.py             Simulate tab: three panels that fill the window
                                 (layout change after M16; the spec's Model,
                                 Single run, Ensemble tabs)
    page_scripts.py             browser script: "Copy plot" buttons, and the
                                 draggable divider beside the model panel
    model_tab.py           M1   model panel: GUI form / Text entry toggle;
                                 M2-4 Check model; model file upload
    single_run_tab.py      M6   single-run panel: end time, seed, Run, step
                                 plot, CSV
    ensemble_tab.py        M9   ensemble panel: N, Δt, end time, seed, progress
                                 bar, plot, CSV
    busy.py                M16  long jobs lock the page; Stop button
    run_helpers.py         M9   seed and model checks shared by both run sections;
                                 M16 "no reaction can fire" note
    validation_tab.py      M10  one button per test; V1, V3; M11 V2; M14 V4, V5
    export_tab.py          M11  Antimony download; M12 SBML and its report
tests/                     one test file per milestone
    test_m1_form.py
    test_m2_parser.py
    test_m3_checker.py
    test_m4_model.py
    test_m5_gillespie.py
    test_m6_single_run.py
    test_firing_cap.py
    test_plot_thinning.py
    test_m7_grid.py
    test_m8_ensemble.py
    test_m9_ensemble_tab.py
    test_m10_validation.py
    test_m11_export_v2.py
    test_m12_sbml.py
    test_m13_events.py
    test_m14_validation.py
    test_m15_state_events.py
    test_m16_edge_cases.py
    test_m16_locking.py
    test_model_file_upload.py
    test_simulate_layout.py    the Simulate tab's panels
    test_app_smoke.py      the app starts without errors
checks/
    seed_study.py          hand checks: statistical tests over many seeds
                           (python checks/seed_study.py m5 / m8 / v1 / v2 / v4 / v5)
validation/
    tellurium_reference.py M11  standalone script (needs only Tellurium): writes
                                 the reference CSV for V2; downloadable in the app
    tellurium_reference.csv     V2's reference, made by that script and built
                                 into the app (team request after M16)
docs/
    specification_v3.md
    DEPLOY.md              M16  how to deploy on Streamlit Community Cloud
    acceptance/M1.md ...   hand checks for each milestone
```

## Milestone status

| Milestone | Status |
| --- | --- |
| M1 Model-entry form | accepted |
| M2 Parse reactions | accepted |
| M3 Parse values, events and errors | accepted |
| M4 Stoichiometry and propensities | accepted |
| M5 Single Gillespie run (engine) | accepted |
| M6 Step plot and CSV | accepted |
| M7 Grid sampling | accepted |
| M8 Ensemble statistics and seeds | accepted |
| M9 Ensemble interface | accepted |
| M10 V1 and V3 from the Validation tab | accepted |
| M11 Antimony export and V2 | accepted (V2 pass marks recalibrated, team decision) |
| M12 SBML export | accepted |
| M13 Fixed-time events | accepted |
| M14 V4 and V5 from the Validation tab | accepted (V5 pass mark kept as in the spec; known limitation, M14.md) |
| M15 State-triggered events | accepted |
| M16 Usability and deployment | accepted; layout changed afterwards to one Simulate tab (M16.md part F) |
