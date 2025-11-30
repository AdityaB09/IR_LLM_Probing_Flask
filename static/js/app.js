// static/js/app.js

function showLoader(mode) {
  const overlay = document.getElementById("global-loader");
  if (!overlay) return;

  const phaseEl = document.getElementById("loader-phase");
  const subEl = document.getElementById("loader-sub");

  const runPhases = [
    {
      title: "Spinning up probe…",
      sub: "Freezing encoder weights and wiring the linear classifier.",
    },
    {
      title: "Sweeping layers…",
      sub: "Extracting hidden states from all transformer blocks.",
    },
    {
      title: "Measuring accuracy & F1…",
      sub: "Scoring each layer on the held-out split.",
    },
    {
      title: "Calibrating probabilities…",
      sub: "Computing ECE to see how trustworthy scores are.",
    },
  ];

  const comparePhases = [
    {
      title: "Launching both models…",
      sub: "Loading tokenizers and encoders for the chosen pair.",
    },
    {
      title: "Running parallel probes…",
      sub: "Sweeping layers for each model on the same dataset.",
    },
    {
      title: "Overlaying curves…",
      sub: "Aligning layerwise F1 profiles for comparison.",
    },
    {
      title: "Summarising story…",
      sub: "Turning metrics into a human-readable comparison.",
    },
  ];

  const phases = mode === "compare" ? comparePhases : runPhases;

  let idx = 0;
  function setPhase(i) {
    if (!phaseEl || !subEl) return;
    phaseEl.textContent = phases[i].title;
    subEl.textContent = phases[i].sub;
  }

  setPhase(0);
  overlay.classList.remove("hidden");

  const intervalId = window.setInterval(() => {
    idx = (idx + 1) % phases.length;
    setPhase(idx);
  }, 1600);

  overlay.dataset.intervalId = String(intervalId);
}

document.addEventListener("DOMContentLoaded", () => {
  const runForm = document.getElementById("run-form");
  if (runForm) {
    runForm.addEventListener("submit", () => showLoader("run"));
  }

  const compareForm = document.getElementById("compare-form");
  if (compareForm) {
    compareForm.addEventListener("submit", () => showLoader("compare"));
  }
});

window.addEventListener("load", () => {
  const overlay = document.getElementById("global-loader");
  if (!overlay) return;
  const intervalId = overlay.dataset.intervalId;
  if (intervalId) {
    window.clearInterval(Number(intervalId));
    delete overlay.dataset.intervalId;
  }
  overlay.classList.add("hidden");
});
