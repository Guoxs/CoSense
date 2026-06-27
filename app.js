const demoData = window.MAPUS_DEMO_DATA;
const fallbackLogData = window.MAPUS_LOG_FALLBACK || {};

let activeScenario = 0;
let activeLogType = "coordinator";
const selectedParticipantByScenario = {};
const logSourceCache = {};
const logTextCache = {};

const demoImageNames = {
  area_blocked: {
    default: "default_area_blocked_p1.png",
    instruction: "instruction_area_blocked_p1.png",
  },
  mid_path_visiting: {
    default: "default_mid_path_visiting_p1.png",
    instruction: "instruction_mid_path_visiting_p1.png",
  },
  priority_area: {
    default: "default_priority_area_p1.png",
    instruction: "instruction_priority_area_p1.png",
  },
  "high-crime": {
    default: "default_high-crime_p6.png",
    instruction: "instruction_high-crime_p6.png",
  },
  "land-use": {
    default: "default_land-use_p1.png",
    instruction: "instruction_land-use_p1.png",
  },
  "low-economic": {
    default: "default_low-economic_p3.png",
    instruction: "instruction_low-economic_p3.png",
  },
};

const scenarioDetails = {
  area_blocked: {
    participant: "3686-20080208",
    description: "Avoid newly blocked cells while keeping the route useful.",
    legendText: "area blocked",
    legendStyle: "filled",
    legendColor: "#E84A5F",
  },
  mid_path_visiting: {
    participant: "6011-20080208",
    description: "Refine the route to visit required intermediate cells.",
    legendText: "area being visited",
    legendStyle: "filled",
    legendColor: "#FF8C00",
  },
  priority_area: {
    participant: "9657-20080208",
    description: "Increase sensing around priority cells.",
    legendText: "area need priority sensed",
    legendStyle: "filled",
    legendColor: "#00A087",
  },
  "high-crime": {
    participant: "10102-20080206",
    description: "Shift sensing toward high-crime target regions.",
    legendText: "high-crime sensing area",
    legendStyle: "outline",
    legendColor: "#505050",
  },
  "land-use": {
    participant: "6547-20080208",
    description: "Collect data from target land-use areas.",
    legendText: "land-use sensing area",
    legendStyle: "outline",
    legendColor: "#505050",
  },
  "low-economic": {
    participant: "2131-20080206",
    description: "Prioritize under-observed low-economic areas.",
    legendText: "low-economic sensing area",
    legendStyle: "outline",
    legendColor: "#505050",
  },
};

const logSourceByScenario = {
  area_blocked: { dir: "area_blocked" },
  mid_path_visiting: { dir: "mid_path_visiting" },
  priority_area: { dir: "priority_area" },
  "high-crime": { dir: "high_crime" },
  "land-use": { dir: "land_use" },
  "low-economic": { dir: "low_economic" },
};

function $(selector) {
  return document.querySelector(selector);
}

function displayParticipantId(workerId) {
  return String(workerId || "").replace(/-\d{8}$/, "");
}

function renderScenarioList() {
  const list = $("#scenarioList");
  list.innerHTML = "";
  demoData.scenarios.forEach((scenario, index) => {
    const details = scenarioDetails[scenario.key];
    const button = document.createElement("button");
    button.className = `scenario-button${index === activeScenario ? " active" : ""}`;
    button.type = "button";
    button.innerHTML = `<strong>${scenario.label}</strong>`;
    button.addEventListener("click", () => {
      activeScenario = index;
      renderDemo();
    });
    list.appendChild(button);
  });
}

function renderDemo() {
  const scenario = demoData.scenarios[activeScenario];
  const images = demoImageNames[scenario.key];
  const details = scenarioDetails[scenario.key];
  renderScenarioList();
  $("#scenarioTitle").textContent = scenario.label;
  $("#scenarioSubtitle").textContent = details?.description ?? scenario.short;
  renderScenarioLegend(details);
  $("#defaultMetrics").textContent = "";
  $("#instructionMetrics").textContent = "";
  $("#defaultDemoImage").src = `assets/figs/adaptability/${images.default}`;
  $("#instructionDemoImage").src = `assets/figs/adaptability/${images.instruction}`;
  $("#defaultDemoImage").alt = `${scenario.label} default route`;
  $("#instructionDemoImage").alt = `${scenario.label} instruction-aware route`;
  $("#demoNote").textContent = `Highlighted participant: ${displayParticipantId(
    details?.participant ?? scenario.highlightToken,
  )}. Left: original route. Right: adapted route.`;
  renderLogs();
}

function renderScenarioLegend(details) {
  const legend = $("#scenarioLegend");
  if (!legend || !details) return;
  const isOutline = details.legendStyle === "outline";
  legend.innerHTML = `
    <span
      class="scenario-legend-box${isOutline ? " outline" : ""}"
      style="${isOutline ? `border-color: ${details.legendColor}` : `background: ${details.legendColor}`}"
    ></span>
    <span>${details.legendText}</span>
  `;
}

async function renderLogs() {
  const scenario = demoData.scenarios[activeScenario];
  const source = await getLogSource(scenario);
  const viewer = $("#logViewer");
  const meta = $("#logMeta");
  const selectorWrap = $("#participantSelectWrap");
  if (!source) {
    meta.textContent = "";
    meta.hidden = true;
    viewer.textContent = "";
    if (selectorWrap) selectorWrap.hidden = true;
    return;
  }

  const details = scenarioDetails[scenario.key];
  const participants = source.participants;
  if (!selectedParticipantByScenario[scenario.key]) {
    selectedParticipantByScenario[scenario.key] = getHighlightedParticipant(source, details);
  }

  let active = source.coordinator;
  if (activeLogType === "participant") {
    active = getSelectedParticipant(source, details);
  }

  renderParticipantSelect(participants, details, activeLogType === "participant");

  meta.textContent = "";
  meta.hidden = true;
  viewer.textContent = "Loading log...";
  viewer.textContent = await fetchLogText(active.path);
  viewer.scrollTop = 0;

  document.querySelectorAll(".log-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.logType === activeLogType);
  });
}

async function getLogSource(scenario) {
  if (logSourceCache[scenario.key]) return logSourceCache[scenario.key];
  const cfg = logSourceByScenario[scenario.key];
  const details = scenarioDetails[scenario.key];
  if (!cfg) return null;

  try {
    const result = await fetchJson(`data/${cfg.dir}/result.json`);
    const problemIdx = result.problem_idx;
    const participants = getParticipantIdsFromResult(result).map((workerId) => ({
      workerId,
      isHighlighted: workerId === details?.participant,
      path: `data/${cfg.dir}/problem#${problemIdx}_participant_${workerId}.log`,
    }));
    participants.sort((a, b) => Number(b.isHighlighted) - Number(a.isHighlighted) || a.workerId.localeCompare(b.workerId));
    const source = {
      highlightParticipant: details?.participant,
      coordinator: {
        path: `data/${cfg.dir}/coordinator#${problemIdx}.log`,
      },
      participants,
    };
    logSourceCache[scenario.key] = source;
    return source;
  } catch (error) {
    const fallback = fallbackLogData[scenario.key];
    if (fallback) {
      logSourceCache[scenario.key] = fallback;
      return fallback;
    }
    console.error(`Failed to load log source for ${scenario.key}`, error);
    return null;
  }
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Failed to load ${path}`);
  return response.json();
}

async function fetchLogText(path) {
  if (!path) return "No log file selected.";
  if (logTextCache[path]) return logTextCache[path];
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const text = await response.text();
    logTextCache[path] = text;
    return text;
  } catch (error) {
    const fallback = findFallbackLogByPath(path);
    if (fallback?.content) {
      logTextCache[path] = fallback.content;
      return fallback.content;
    }
    return `Unable to load ${path}.`;
  }
}

function findFallbackLogByPath(path) {
  for (const entry of Object.values(fallbackLogData)) {
    if (entry?.coordinator?.path === path) return entry.coordinator;
    const participant = entry?.participants?.find((item) => item.path === path);
    if (participant) return participant;
  }
  return null;
}

function getParticipantIdsFromResult(result) {
  const usage = result?.agent_result?.llm_usage?.participants_per_worker;
  if (usage && typeof usage === "object") return Object.keys(usage);
  const paths = result?.agent_result?.worker_paths;
  if (paths && typeof paths === "object") return Object.keys(paths);
  return result?.agent_result?.selected_workers || [];
}

function getHighlightedParticipant(source, details) {
  const participants = source.participants || [];
  const highlightId = source.highlightParticipant || details?.participant;
  const highlighted =
    participants.find((item) => item.workerId === highlightId || item.isHighlighted) || participants[0];
  return highlighted?.workerId || highlightId || "";
}

function getSelectedParticipant(source, details) {
  const participants = source.participants || [];
  const selectedId = selectedParticipantByScenario[demoData.scenarios[activeScenario].key] ||
    getHighlightedParticipant(source, details);
  return (
    participants.find((item) => item.workerId === selectedId) ||
    participants.find((item) => item.isHighlighted) ||
    participants[0] ||
    {}
  );
}

function renderParticipantSelect(participants, details, shouldShow) {
  const wrap = $("#participantSelectWrap");
  const select = $("#participantSelect");
  if (!wrap || !select) return;
  wrap.hidden = !shouldShow;
  if (!shouldShow) return;

  const scenario = demoData.scenarios[activeScenario];
  const highlightId = logSourceCache[scenario.key]?.highlightParticipant || details?.participant;
  const selectedId = selectedParticipantByScenario[scenario.key] || highlightId;
  select.innerHTML = "";
  participants.forEach((participant) => {
    const option = document.createElement("option");
    option.value = participant.workerId;
    option.textContent =
      participant.workerId === highlightId || participant.isHighlighted
        ? `${displayParticipantId(participant.workerId)} (highlighted)`
        : displayParticipantId(participant.workerId);
    if (participant.workerId === highlightId || participant.isHighlighted) {
      option.className = "highlight-participant-option";
    }
    select.appendChild(option);
  });
  select.value = selectedId;
  select.classList.toggle("highlight-selected", selectedId === highlightId);
}

function initLogTabs() {
  document.querySelectorAll(".log-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeLogType = tab.dataset.logType || "coordinator";
      renderLogs();
    });
  });

  const participantSelect = $("#participantSelect");
  if (participantSelect) {
    participantSelect.addEventListener("change", () => {
      const scenario = demoData.scenarios[activeScenario];
      selectedParticipantByScenario[scenario.key] = participantSelect.value;
      renderLogs();
    });
  }
}

function initDetailPanels() {
  document.querySelectorAll(".details-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      const target = document.getElementById(button.dataset.target);
      if (!target) return;
      const willShow = target.hidden;
      target.hidden = !willShow;
      button.textContent = willShow ? "Hide Details" : "Details";
      button.setAttribute("aria-expanded", String(willShow));
    });
  });

  document.querySelectorAll(".detail-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const group = tab.closest(".details-content");
      if (!group) return;
      group.querySelectorAll(".detail-tab").forEach((item) => {
        item.classList.toggle("active", item === tab);
      });
      group.querySelectorAll(".detail-pane").forEach((pane) => {
        pane.classList.toggle("active", pane.id === tab.dataset.tabTarget);
      });
    });
  });
}

function init() {
  if (!demoData || !demoData.scenarios?.length) {
    $("#scenarioTitle").textContent = "Demo data is unavailable";
    return;
  }
  initLogTabs();
  initDetailPanels();
  renderDemo();
}

window.addEventListener("load", init);
window.addEventListener("resize", () => {
  renderDemo();
});
