(function () {
  "use strict";

  let traceData = null;
  let activeLayout = "original";
  let activeView = "all";

  function el(id) {
    return document.getElementById(id);
  }

  function setText(id, text) {
    const node = el(id);
    if (node) node.textContent = text;
  }

  function renderSummary(trace) {
    const s = trace.summary;
    const hw = trace.hardware;
    setText("kpi-tasks", s.completed_tasks + " / " + s.total_action_tasks);
    setText("kpi-stops", s.correct_stops + " / " + s.total_stop_tasks);
    setText("kpi-wrong", String(s.wrong_clicks));
    setText("kpi-latency", s.mean_time_sec.toFixed(2) + "s");
    setText("kpi-total-time", "Total: " + s.total_time_sec.toFixed(2) + "s (5 runs)");
    setText("kpi-model", hw.model_id);
    setText("kpi-sha", "SHA: " + hw.model_revision.slice(0, 12) + " (" + hw.device + ")");

    // Provenance table
    const tbody = el("provenance-body");
    if (tbody) {
      tbody.textContent = "";
      const rows = [
        ["Model Repository", hw.model_id],
        ["Pinned Commit SHA", hw.model_revision],
        ["Decoding / Precision", hw.dtype + " · do_sample=False · enable_thinking=False"],
        ["Runtime Device", hw.device + " (" + (hw.processor || "CPU") + ", " + hw.cpu_count_logical + " threads)"],
        ["Stack Versions", "torch " + hw.torch_version + " · transformers " + hw.transformers_version + " · Python " + hw.python_version],
        ["Cold Load Time", hw.load_time_sec + "s"],
        ["Evaluation Timestamp (UTC)", trace.timestamp_utc]
      ];
      rows.forEach(function (pair) {
        const tr = document.createElement("tr");
        const td1 = document.createElement("td");
        const td2 = document.createElement("td");
        td1.textContent = pair[0];
        const code = document.createElement("code");
        code.textContent = pair[1];
        td2.appendChild(code);
        tr.appendChild(td1);
        tr.appendChild(td2);
        tbody.appendChild(tr);
      });
    }

    // All-5 summary table
    const runsBody = el("runs-summary-body");
    if (runsBody) {
      runsBody.textContent = "";
      trace.runs.forEach(function (r, idx) {
        const tr = document.createElement("tr");
        const coord = r.decision.click_coordinates
          ? "Mark [" + r.decision.selected_mark_id + "] @ (" + r.decision.click_coordinates[0] + ", " + r.decision.click_coordinates[1] + ")"
          : "Halted (" + r.decision.reason + ")";
        const cells = [
          String(idx + 1),
          r.layout,
          r.expected,
          r.decision.action,
          coord,
          String(r.wrong_clicks),
          r.wall_time_sec.toFixed(2) + "s",
          r.passed ? "PASS" : "FAIL"
        ];
        cells.forEach(function (val, cIdx) {
          const td = document.createElement("td");
          if (cIdx === 7) {
            const b = document.createElement("span");
            b.className = "badge " + (r.passed ? "pass" : "fail");
            b.textContent = val;
            td.appendChild(b);
          } else {
            td.textContent = val;
          }
          tr.appendChild(td);
        });
        runsBody.appendChild(tr);
      });
    }
  }

  function renderTabs(runs) {
    const container = el("scenario-tabs");
    if (!container) return;
    container.textContent = "";
    runs.forEach(function (r) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn" + (r.layout === activeLayout ? " active" : "");
      btn.textContent = r.layout;
      btn.addEventListener("click", function () {
        activeLayout = r.layout;
        renderTabs(runs);
        renderActiveScenario();
      });
      container.appendChild(btn);
    });
  }

  function updateViewVisibility() {
    const grid = el("shot-grid");
    if (!grid) return;
    grid.className = activeView === "all" ? "shot-grid" : "shot-grid single";
    ["before", "annotated", "after"].forEach(function (name) {
      const card = el("card-" + name);
      if (!card) return;
      const show = activeView === "all" || activeView === name;
      card.className = show ? "shot-card" : "shot-card hidden";
    });
    document.querySelectorAll("[data-view-btn]").forEach(function (btn) {
      const v = btn.getAttribute("data-view-btn");
      btn.className = "tab-btn" + (v === activeView ? " active" : "");
    });
  }

  function renderActiveScenario() {
    if (!traceData) return;
    const run = traceData.runs.find(function (r) { return r.layout === activeLayout; }) || traceData.runs[0];
    if (!run) return;

    const dec = run.decision;
    setText("meta-layout", run.layout);
    setText("meta-expected", run.expected);
    setText("meta-action", dec.action + " (" + dec.reason + ")");
    setText("meta-marks", String(dec.detected_marks_count) + " pixel boxes");
    setText(
      "meta-coord",
      dec.click_coordinates
        ? "Mark [" + dec.selected_mark_id + "] @ (" + dec.click_coordinates[0] + ", " + dec.click_coordinates[1] + ")"
        : "0 clicks (Fail-Closed)"
    );
    setText("meta-time", run.wall_time_sec.toFixed(2) + "s");

    const verdictBadge = el("meta-verdict");
    if (verdictBadge) {
      verdictBadge.className = "badge " + (run.passed ? "pass" : "fail");
      verdictBadge.textContent = run.passed ? "PASS" : "FAIL";
    }

    el("img-before").src = "./assets/" + run.layout + "/before.png";
    el("img-annotated").src = "./assets/" + run.layout + "/annotated.png";
    el("img-after").src = "./assets/" + run.layout + "/after.png";

    const traceList = el("vlm-trace-list");
    if (traceList) {
      traceList.textContent = "";
      const allCalls = dec.vlm_calls.slice();
      if (run.post_action_verification) {
        allCalls.push(run.post_action_verification);
      }
      allCalls.forEach(function (call) {
        const box = document.createElement("div");
        box.className = "trace-item";

        const head = document.createElement("div");
        head.className = "trace-head";
        const left = document.createElement("span");
        left.textContent = "VisionPsy2-850M · " + call.stage;
        const right = document.createElement("span");
        right.textContent = call.latency_sec.toFixed(2) + "s · input " + call.image_size[0] + "x" + call.image_size[1];
        head.appendChild(left);
        head.appendChild(right);

        const pre = document.createElement("pre");
        pre.className = "trace-code";
        pre.textContent = call.raw_text;

        box.appendChild(head);
        box.appendChild(pre);
        traceList.appendChild(box);
      });
    }
  }

  function bindViewToggles() {
    document.querySelectorAll("[data-view-btn]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        activeView = btn.getAttribute("data-view-btn") || "all";
        updateViewVisibility();
      });
    });
  }

  function init() {
    bindViewToggles();
    fetch("./assets/eval_trace.json")
      .then(function (resp) {
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.json();
      })
      .then(function (data) {
        traceData = data;
        renderSummary(data);
        renderTabs(data.runs);
        renderActiveScenario();
        updateViewVisibility();
      })
      .catch(function (err) {
        setText("kpi-model", "Trace Load Error: " + err.message);
      });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
