# Deploying the app (M16)

The app is deployed on **Streamlit Community Cloud**, which runs a Streamlit
app straight from a GitHub repository, for free, at a public link. Streamlit
changes its website from time to time, so if a button below has a different
name, look for the closest match, or see Streamlit's own deployment guide
(docs.streamlit.io, "Deploy your app").

## What the repository already has

- `app.py` at the top level: the file Streamlit runs.
- `requirements.txt`: the libraries the app needs (Streamlit, pandas, NumPy,
  Plotly, python-libsbml, and pytest). Tellurium is deliberately **not** in
  it: it is for validation only, and V2 on the public app works by uploading
  the reference CSV (see `docs/acceptance/M11.md`).
- `.streamlit/config.toml`: app settings (developer menu hidden). Make sure
  this hidden folder was committed: on GitHub, the repository's file list
  should show `.streamlit`.

## Steps (about 10 minutes)

1. **Push the final code to GitHub** (branch `main`), as for every milestone.
   The repository can be public or private.
2. Go to **share.streamlit.io** and sign in with the GitHub account that owns
   the repository. The first time, allow Streamlit to access your
   repositories.
3. Choose **Create app** (or **New app**), then the option to deploy from a
   GitHub repository.
4. Fill in:
   - **Repository:** your repository, e.g. `your-name/stochsim-platform`;
   - **Branch:** `main`;
   - **Main file path:** `app.py`;
   - **App URL:** pick a short, readable name if offered.
5. Under **Advanced settings**, choose **Python 3.12** (the tests were run
   with Python 3.12 and 3.13).
6. Press **Deploy**. The first start installs the libraries and takes a few
   minutes; later visits are quick.

## Check the deployed app

- [ ] The link opens the app for someone who is not signed in to anything
- [ ] Simulate tab → Check model shows "Model OK. (expand for details)" for the example model.
- [ ] Model tab → Check model shows "Model OK." for the example model.
- [ ] Single run and Ensemble run and download their CSVs.
- [ ] Export tab shows "0 errors" for the SBML (this confirms python-libsbml
  installed).
- [ ] Validation tab: V1, V3, V4 and V5 run. V2 asks for the reference CSV
  (Tellurium is not installed on the public app). Its "Download
  tellurium_reference.py" button gives a standalone script; run it on a
  computer with Tellurium and upload the CSV it writes to run V2.
- [ ] Record the public link in the README and the final report.

## If something goes wrong

- **The app shows an error while starting:** open **Manage app** (bottom
  right of the app page) to see the log. A missing library usually means
  `requirements.txt` was not committed or has a typo.
- **The app "falls asleep":** Community Cloud stops apps that have not been
  used for a while. Opening the link wakes it up in about a minute. Open it
  shortly before a demo.
- **Code changes:** every push to `main` updates the app automatically
  within a minute or two. After the Week 9 code freeze, push only fixes.
