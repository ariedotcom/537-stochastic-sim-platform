"""Small browser scripts for the page (team requests after M16).

1. A "Copy plot" button in every plot's toolbar (next to Plotly's own
   "Download plot as a png"), which puts the plot on the clipboard as a PNG
   picture, ready to paste into a document or slides.
2. A draggable divider between the Simulate tab's model panel and the plot
   panels, so the model panel can be made wider or narrower.

Streamlit has no setting for either, so they are done with JavaScript run
in the page (st.html with unsafe_allow_javascript=True). The script is
fixed text written here (it never includes anything a user typed), and it
only adds the button and the divider; it changes nothing that Streamlit or
the simulator does.

How the copy works: a Plotly plot is drawn as a few stacked SVG layers. The
script stacks copies of those layers into one SVG picture on the page's
background colour (white in light mode, dark grey in dark mode, so the
plot's text stays readable), draws that onto a canvas at twice the screen resolution (so it stays sharp when pasted), and
writes the PNG to the clipboard. The browser may draw the text in a slightly
different font from the screen: an SVG drawn as a picture cannot use the
page's web fonts.
"""

from __future__ import annotations

import streamlit as st

# Narrowest and widest the model panel can be dragged to, as a share of the
# page width (it starts at 1/4: ui/simulate_tab.py).
MIN_MODEL_SHARE = 0.15
MAX_MODEL_SHARE = 0.60

_SCRIPT = """
<script>
(function () {
  if (window.__stochsimPageScripts) { return; }   // once per page, not per rerun
  window.__stochsimPageScripts = true;
  const NS = "http://www.w3.org/2000/svg";

  // ---------------------------------------------------------------- copy
  const COPY_ICON = "M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 " +
                    "1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z";

  // The picture's background is the page's, so the plot's text stays
  // readable in dark mode too (its text is light there).
  function pageBackground() {
    const page = document.querySelector(".stApp") || document.body;
    const colour = getComputedStyle(page).backgroundColor;
    const clear = !colour || colour === "transparent" || colour === "rgba(0, 0, 0, 0)";
    return clear ? "white" : colour;
  }

  function plotPng(plot) {
    const layers = plot.querySelectorAll("svg.main-svg");
    const box = layers[0].getBoundingClientRect();
    const width = Math.round(box.width), height = Math.round(box.height);
    const picture = document.createElementNS(NS, "svg");
    picture.setAttribute("xmlns", NS);
    picture.setAttribute("width", width);
    picture.setAttribute("height", height);
    picture.setAttribute("viewBox", "0 0 " + width + " " + height);
    const background = document.createElementNS(NS, "rect");
    background.setAttribute("width", "100%");
    background.setAttribute("height", "100%");
    background.setAttribute("fill", pageBackground());
    picture.appendChild(background);
    layers.forEach(function (layer) {
      const copy = layer.cloneNode(true);
      copy.setAttribute("x", 0);
      copy.setAttribute("y", 0);
      picture.appendChild(copy);
    });
    const text = new XMLSerializer().serializeToString(picture);
    const url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(text);
    return new Promise(function (resolve, reject) {
      const image = new Image();
      image.onload = function () {
        const scale = 2;
        const canvas = document.createElement("canvas");
        canvas.width = width * scale;
        canvas.height = height * scale;
        const context = canvas.getContext("2d");
        context.scale(scale, scale);
        context.drawImage(image, 0, 0);
        canvas.toBlob(function (blob) {
          blob ? resolve(blob) : reject(new Error("no picture"));
        }, "image/png");
      };
      image.onerror = function () { reject(new Error("no picture")); };
      image.src = url;
    });
  }

  function say(button, message) {
    button.setAttribute("data-title", message);
    setTimeout(function () { button.setAttribute("data-title", "Copy plot"); }, 2000);
  }

  function copyPlot(button) {
    const plot = button.closest(".js-plotly-plot");
    if (!plot || !navigator.clipboard || !window.ClipboardItem) {
      say(button, "Copying is not supported in this browser");
      return;
    }
    // The picture is passed as a promise, so the clipboard is written within
    // the click (Safari needs this).
    navigator.clipboard.write([new ClipboardItem({"image/png": plotPng(plot)})])
      .then(function () { say(button, "Copied"); },
            function () { say(button, "Could not copy"); });
  }

  function addCopyButtons() {
    document.querySelectorAll(".js-plotly-plot .modebar").forEach(function (bar) {
      if (bar.querySelector(".stochsim-copy")) { return; }
      const group = document.createElement("div");
      group.className = "modebar-group";
      const button = document.createElement("a");
      button.className = "modebar-btn stochsim-copy";
      button.setAttribute("rel", "tooltip");
      button.setAttribute("data-title", "Copy plot");
      button.setAttribute("aria-label", "Copy plot");
      // Built element by element: Streamlit's HTML cleaner drops a script
      // whose text contains markup.
      const icon = document.createElementNS(NS, "svg");
      icon.setAttribute("viewBox", "0 0 24 24");
      icon.setAttribute("class", "icon");
      icon.setAttribute("height", "1em");
      icon.setAttribute("width", "1em");
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", COPY_ICON);
      icon.appendChild(path);
      button.appendChild(icon);
      button.addEventListener("click", function (event) {
        event.preventDefault();
        copyPlot(button);
      });
      group.appendChild(button);
      bar.insertBefore(group, bar.firstChild);
    });
  }

  // ------------------------------------------------------------- divider
  const MIN_SHARE = MIN_SHARE_VALUE, MAX_SHARE = MAX_SHARE_VALUE;
  let share = parseFloat(sessionStorage.getItem("stochsimModelShare")) || null;
  let dragging = false;

  const handle = document.createElement("div");
  handle.className = "stochsim-divider";
  handle.title = "Drag to resize the model panel";
  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-label", "Resize the model panel");
  const style = document.createElement("style");
  style.textContent =
    ".stochsim-divider { position: fixed; width: 12px; cursor: col-resize; z-index: 50;" +
    "  display: none; touch-action: none; }" +
    ".stochsim-divider::after { content: ''; position: absolute; left: 5px; top: 0;" +
    "  bottom: 0; width: 2px; border-radius: 1px; background: transparent; }" +
    ".stochsim-divider:hover::after, .stochsim-divider.dragging::after {" +
    "  background: rgba(128, 128, 128, 0.5); }" +
    "body.stochsim-resizing { cursor: col-resize; user-select: none; }";
  document.head.appendChild(style);
  document.body.appendChild(handle);

  function columns() {
    const panel = document.querySelector(".st-key-sim_model_panel");
    const left = panel && panel.closest('[data-testid="stColumn"]');
    const right = left && left.nextElementSibling;
    return left && right ? {left: left, right: right, row: left.parentElement} : null;
  }

  function applyShare(found) {
    if (share === null) { return; }
    const flex = "0 0 calc(" + (share * 100).toFixed(2) + "% - 0.5rem)";
    if (found.left.style.getPropertyValue("flex") !== flex) {
      found.left.style.setProperty("flex", flex, "important");
      found.left.style.setProperty("width", "auto", "important");
      found.left.style.setProperty("max-width", "none", "important");
      found.right.style.setProperty("flex", "1 1 0%", "important");
      found.right.style.setProperty("width", "auto", "important");
      found.right.style.setProperty("max-width", "none", "important");
    }
  }

  let lastResize = 0;
  function resizePlots(now) {
    if (now - lastResize > 100) {        // plots follow their new width
      lastResize = now;
      window.dispatchEvent(new Event("resize"));
    }
  }

  function placeHandle() {
    const found = columns();
    const leftBox = found && found.left.getBoundingClientRect();
    if (!found || leftBox.width === 0) {        // another tab is showing
      handle.style.display = "none";
      return;
    }
    applyShare(found);
    const rightBox = found.right.getBoundingClientRect();
    const rowBox = found.row.getBoundingClientRect();
    handle.style.display = "block";
    handle.style.left = ((leftBox.right + rightBox.left) / 2 - 6) + "px";
    handle.style.top = rowBox.top + "px";
    handle.style.height = rowBox.height + "px";
  }

  handle.addEventListener("pointerdown", function (event) {
    dragging = true;
    handle.setPointerCapture(event.pointerId);
    handle.classList.add("dragging");
    document.body.classList.add("stochsim-resizing");
  });
  handle.addEventListener("pointermove", function (event) {
    if (!dragging) { return; }
    const found = columns();
    if (!found) { return; }
    const rowBox = found.row.getBoundingClientRect();
    share = Math.min(MAX_SHARE, Math.max(MIN_SHARE, (event.clientX - rowBox.left) / rowBox.width));
    applyShare(found);
    resizePlots(performance.now());
  });
  function stopDragging(event) {
    if (!dragging) { return; }
    dragging = false;
    handle.classList.remove("dragging");
    document.body.classList.remove("stochsim-resizing");
    if (share !== null) { sessionStorage.setItem("stochsimModelShare", share); }
    lastResize = 0;
    resizePlots(performance.now() + 1000);
  }
  handle.addEventListener("pointerup", stopDragging);
  handle.addEventListener("pointercancel", stopDragging);
  handle.addEventListener("dblclick", function () {       // back to the 1/4 start
    share = null;
    sessionStorage.removeItem("stochsimModelShare");
    const found = columns();
    if (found) {
      [found.left, found.right].forEach(function (column) {
        ["flex", "width", "max-width"].forEach(function (name) {
          column.style.removeProperty(name);
        });
      });
    }
    lastResize = 0;
    resizePlots(performance.now() + 1000);
  });

  // ------------------------------------------------------------- keep up
  // Streamlit redraws parts of the page on every rerun: keep the copy buttons
  // and the divider in place.
  function tick() {
    addCopyButtons();
    placeHandle();
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
"""


def render() -> None:
    """Add the copy buttons and the divider (once per page; see _SCRIPT)."""
    script = (_SCRIPT.replace("MIN_SHARE_VALUE", str(MIN_MODEL_SHARE))
                     .replace("MAX_SHARE_VALUE", str(MAX_MODEL_SHARE)))
    st.html(script, unsafe_allow_javascript=True)
