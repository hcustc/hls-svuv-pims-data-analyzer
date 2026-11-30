const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname,
  "../../../src/bl03u_masstool/frontends/web_app/static/app.js"), "utf8");

function openPage() {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) {
      const listeners = new Map();
      elements.set(id, {
        value: "", style: {}, dataset: {}, parentElement: { clientWidth: 800 },
        classList: { toggle() {}, contains: () => false },
        closest: () => null, setAttribute(key, value) { this[key] = value; },
        getContext: () => ({ setTransform() {}, clearRect() {}, fillText() {} }),
        addEventListener: (type, handler) => listeners.set(type, handler),
        fire: (type, event) => listeners.get(type)(event),
      });
    }
    return elements.get(id);
  }
  const tabs = ["species", "curve", "all"].map((mode) => {
    const tab = element(mode);
    tab.dataset.table = mode;
    return tab;
  });
  const storage = new Map();
  const timers = new Set();
  const app = vm.createContext({
    URL, URLSearchParams,
    window: { location: new URL("https://spectra.example/ui"), addEventListener() {} },
    document: { getElementById: element, addEventListener() {},
      querySelectorAll: (selector) => selector === ".tab-button" ? tabs : [] },
    localStorage: { getItem: (key) => storage.get(key), setItem: (k, v) => storage.set(k, v) },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    setTimeout: (callback) => { timers.add(callback); return callback; },
    clearTimeout: (callback) => timers.delete(callback),
  });
  vm.runInContext(script, app);
  return { app, element, storage, timers, state: vm.runInContext("state", app) };
}

test("all API overrides are validated before use or storage", () => {
  const { app, storage } = openPage();
  const key = "bl03u_api_base_url";
  storage.set(key, "http://127.0.0.1:8000");
  app.window.BL03U_API_BASE_URL = "https://localhost.example";
  for (const value of ["https://external.example", "file://localhost/tmp", "malformed"]) {
    app.window.location.search = new URLSearchParams({ api: value });
    assert.equal(app.resolveApiBase(), "http://127.0.0.1:8000");
    assert.equal(storage.get(key), "http://127.0.0.1:8000");
  }
  storage.set(key, "https://external.example");
  assert.equal(app.resolveApiBase(), app.window.location.origin);
  app.window.BL03U_API_BASE_URL = "https://localhost:8443";
  assert.equal(app.resolveApiBase(), "https://localhost:8443");
  app.window.location.search = "?api_base=https://spectra.example/backend/";
  assert.equal(app.resolveApiBase(), "https://spectra.example/backend");
  assert.equal(storage.get(key), "https://spectra.example/backend");
});

test("PIE submits zero decimal places", () => {
  const { app, element } = openPage();
  element("energy-decimals").value = "0";
  assert.equal(app.payloadFromForm().energy_decimals, 0);
});

test("reset cancels normal and retry timers and queued callbacks ignore a replacement job", async () => {
  for (const retry of [false, true]) {
    const { app, state, timers } = openPage();
    const urls = [];
    app.fetchJson = async (url) => {
      urls.push(url);
      if (retry) throw new Error("busy");
      return { status: "running", message: "working" };
    };
    state.jobId = "old";
    await app.pollProgress("old");
    const timer = state.pollTimer;
    assert.ok(timers.has(timer));
    app.resetPieState();
    assert.equal(timers.size, 0);
    assert.equal(state.pollTimer, null);
    assert.equal(state.pollRetries, 0);
    state.jobId = "new";
    await timer();
    assert.deepEqual(urls, ["/api/pie/progress/old"]);
  }
});

test("in-flight progress, results and failed requests cannot update a replacement job", async () => {
  for (const stage of ["progress", "result", "error"]) {
    const { app, state, element, timers } = openPage();
    let notifyRequest;
    const requested = new Promise((ok) => { notifyRequest = ok; });
    let resolve, reject;
    const pending = new Promise((ok, fail) => { resolve = ok; reject = fail; });
    app.fetchJson = async (url) => {
      if (stage === "result" && url.includes("/progress/")) return { status: "done" };
      notifyRequest(url);
      return pending;
    };
    state.jobId = "old";
    const poll = app.pollProgress("old");
    assert.equal(await requested, stage === "result" ? "/api/pie/result/old" : "/api/pie/progress/old");
    app.resetPieState();
    state.jobId = "new";
    app.setStatus("queued", "new job");
    if (stage === "error") reject(new Error("old error"));
    else resolve({ status: "done", summary: { mz_values: [] } });
    await poll;
    assert.equal(element("status-text").textContent, "new job");
    assert.equal(state.result, null);
    assert.equal(state.logEntries.length, 0);
    assert.equal(timers.size, 0);
  }
});

test("failed curve and export requests report the error and preserve the selected table", async () => {
  const { app, state, element } = openPage();
  state.jobId = "job";
  await app.setTableMode("curve");
  app.fetchJson = async (url) => { throw new Error(url); };
  await element("mz-select").fire("change", { target: { value: "18" } });
  assert.equal(element("status-text").textContent, "/api/pie/curve/job/18");
  assert.match(element("progress-log").textContent, /curve\/job\/18/);
  await element("all").fire("click");
  assert.equal(state.tableMode, "curve");
  assert.equal(element("curve")["aria-pressed"], "true");
  assert.equal(element("all")["aria-pressed"], "false");
  assert.equal(element("status-text").textContent, "/api/pie/export/job");
  assert.match(element("progress-log").textContent, /export\/job/);
  app.fetchJson = async () => ({ rows: [{ mz: 18 }] });
  await element("all").fire("click");
  assert.equal(state.tableMode, "all");
  assert.equal(element("all")["aria-pressed"], "true");
  assert.match(element("table-view").innerHTML, /<td>18<\/td>/);
});


test("automatic PIE persists physical controls and manual integration omits them", () => {
  const { app, state, element } = openPage();
  element("peak-source").value = "auto";
  assert.equal(app.payloadFromForm().tof_min_snr, null);
  element("tof-min-snr").value = "5.5";
  element("detection-min-idx").value = "0";
  const payload = app.payloadFromForm();
  assert.equal(payload.tof_min_snr, 5.5);
  assert.equal(payload.detection_min_idx, 0);
  assert.equal("algorithm" in payload, false);
  app.saveWebProjectSettings(state.projectSettings);
  state.projectSettings = app.loadWebProjectSettings();
  app.applyProjectSettingsToForms();
  assert.equal(Number(element("tof-min-snr").value), 5.5);
  element("peak-source").value = "manual";
  assert.equal("tof_min_snr" in app.payloadFromForm(), false);
});

test("stored detector names and thresholds migrate without changing other PIE settings", () => {
  const { app } = openPage();
  const restored = app.mergeWebProjectSettings({
    function_params: {
      peak_detection: { algorithm: "ensemble", vote_threshold: 0.7, tof_min_snr: 5 },
      pie: { energy_decimals: 3 },
    },
  });
  const peak = restored.function_params.peak_detection;
  assert.equal(peak.tof_min_snr, 5);
  assert.equal(peak.detection_min_idx, null);
  assert.deepEqual(Object.keys(peak).sort(), ["detection_min_idx", "tof_min_snr"]);
  assert.equal(restored.function_params.pie.energy_decimals, 3);
});
