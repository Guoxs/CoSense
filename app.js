const demoData = window.MAPUS_DEMO_DATA;
const fallbackLogData = window.MAPUS_LOG_FALLBACK || {};

let activeScenario = 0;
let activeLogType = "coordinator";
let selectedParticipantByScenario = {};
let playbackStep = -1;
let playbackTimer = null;
let renderVersion = 0;
let logRenderVersion = 0;

const resultCache = {};
let gridInfoPromise = null;
const logSourceCache = {};
const logTextCache = {};

const scenarioDetails = {
  area_blocked: {
    participant: "3686-20080208",
    description: "Avoid newly blocked cells while preserving a useful sensing route.",
    legendText: "blocked cell",
    legendStyle: "filled",
    legendColor: "#E84A5F",
  },
  mid_path_visiting: {
    participant: "6011-20080208",
    description: "Modify the route so the participant visits required intermediate cells.",
    legendText: "required visit",
    legendStyle: "filled",
    legendColor: "#FF8C00",
  },
  priority_area: {
    participant: "9657-20080208",
    description: "Steer sensing effort toward the specified priority cells.",
    legendText: "priority cell",
    legendStyle: "filled",
    legendColor: "#00A087",
  },
  "high-crime": {
    participant: "10102-20080206",
    description: "Shift the sensing plan toward high-crime data collection.",
    legendText: "high-crime target cells",
    legendStyle: "filled",
    legendColor: "#9C2C3A",
  },
  "land-use": {
    participant: "6547-20080208",
    description: "Collect observations from the requested land-use category.",
    legendText: "vegetation target cells",
    legendStyle: "filled",
    legendColor: "#5A8F29",
  },
  "low-economic": {
    participant: "2131-20080206",
    description: "Prioritize sensing for the low-economic data category.",
    legendText: "low-economic target cells",
    legendStyle: "filled",
    legendColor: "#6D5BD0",
  },
};

const sourceByScenario = {
  area_blocked: { dir: "area_blocked", baselineRun: "#1_20260603_143927" },
  mid_path_visiting: { dir: "mid_path_visiting", baselineRun: "#1_20260603_143927" },
  priority_area: { dir: "priority_area", baselineRun: "#1_20260603_143927" },
  "high-crime": { dir: "high_crime", baselineRun: "#6_20260603_152041" },
  "land-use": { dir: "land_use", baselineRun: "#1_20260603_143927" },
  "low-economic": { dir: "low_economic", baselineRun: "#3_20260603_150029" },
};

function $(selector) {
  return document.querySelector(selector);
}

function displayParticipantId(workerId) {
  return String(workerId || "").replace(/-\d{8}$/, "");
}

function getScenario() {
  return demoData.scenarios[activeScenario];
}

function getTargetInfo(result, gridInfo, scenario) {
  const config = result?.config || {};
  const value = config.instruction_value;
  const gridType = scenario.key.replaceAll("-", "_");
  const gridEntry = gridInfo.find((entry) => entry.type === gridType);
  const targets = (gridEntry?.position || [])
    .filter((cell) => Array.isArray(cell) && cell.length >= 2)
    .map(([x, y]) => [Number(x), Number(y)]);
  const valueDescription = Array.isArray(value)
    ? value
        .map((item) => (typeof item === "object" && !Array.isArray(item) ? `${item.type}${item.value !== undefined ? `: ${item.value}` : ""}` : ""))
        .filter(Boolean)
        .join(", ")
    : "";

  return {
    type: config.instruction_type || "requirement update",
    gridType,
    targets,
    displayTargets: targets,
    description: targets.length
      ? `${targets.length} highlighted grid cell${targets.length === 1 ? "" : "s"}`
      : valueDescription || "specified sensing data",
  };
}

function getParticipantIds(result) {
  const baseline = Object.keys(result?.baseline?.worker_paths || {});
  const adapted = Object.keys(result?.agent_result?.worker_paths || {});
  const comparable = adapted.filter((workerId) => baseline.includes(workerId));
  return (comparable.length ? comparable : [...new Set([...adapted, ...baseline])]).sort((a, b) => a.localeCompare(b));
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Failed to load ${path}`);
  return response.json();
}

function getGridInfo() {
  if (!gridInfoPromise) {
    gridInfoPromise = fetchJson("data/grid_info.jsonl").then((gridInfo) => {
      if (!Array.isArray(gridInfo)) throw new Error("Grid information must be an array");
      return gridInfo;
    });
  }
  return gridInfoPromise;
}

async function getScenarioResult(scenario) {
  if (resultCache[scenario.key]) return resultCache[scenario.key];
  const source = sourceByScenario[scenario.key];
  if (!source) throw new Error(`No data source for ${scenario.key}`);

  const [refinementResult, baselineRun, gridInfo] = await Promise.all([
    fetchJson(`data/${source.dir}/result.json`),
    fetchJson(`data/baseline/${encodeURIComponent(source.baselineRun)}/result.json`),
    getGridInfo(),
  ]);
  if (refinementResult.problem_idx !== baselineRun.problem_idx) {
    throw new Error(`Baseline problem id does not match ${scenario.key}`);
  }

  const result = { ...refinementResult, baseline: baselineRun.baseline, gridInfo };
  resultCache[scenario.key] = result;
  return result;
}

function renderScenarioList() {
  const list = $("#scenarioList");
  list.innerHTML = "";
  demoData.scenarios.forEach((scenario, index) => {
    const button = document.createElement("button");
    button.className = `scenario-button${index === activeScenario ? " active" : ""}`;
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === activeScenario));
    button.innerHTML = `<strong>${scenario.label}</strong>`;
    button.addEventListener("click", () => {
      activeScenario = index;
      playbackStep = -1;
      stopPlayback();
      renderDemo();
    });
    list.appendChild(button);
  });
}

async function renderDemo() {
  const scenario = getScenario();
  const details = scenarioDetails[scenario.key];
  const version = ++renderVersion;
  renderScenarioList();
  $("#scenarioTitle").textContent = scenario.label;
  $("#scenarioSubtitle").textContent = details?.description || "Loading interactive case…";
  renderScenarioLegend(details);
  $("#defaultTrajectory").textContent = "Loading trajectory…";
  $("#instructionTrajectory").textContent = "Loading trajectory…";
  $("#eventList").innerHTML = "";

  try {
    const result = await getScenarioResult(scenario);
    if (version !== renderVersion) return;
    renderCase(result, scenario, details);
    renderLogs(result, scenario, details);
  } catch (error) {
    if (version !== renderVersion) return;
    $("#scenarioSubtitle").textContent = "This case data could not be loaded.";
    $("#defaultTrajectory").textContent = "Trajectory unavailable.";
    $("#instructionTrajectory").textContent = "Trajectory unavailable.";
    console.error(error);
  }
}

function renderScenarioLegend(details) {
  const legend = $("#scenarioLegend");
  if (!legend || !details) return;
  const isOutline = details.legendStyle === "outline";
  legend.innerHTML = `<span class="scenario-legend-box${isOutline ? " outline" : ""}" style="${isOutline ? `border-color: ${details.legendColor}` : `background: ${details.legendColor}`}"></span><span>${details.legendText}</span>`;
  legend.setAttribute("aria-label", details.legendText);
}

function renderCase(result, scenario, details) {
  const participantIds = getParticipantIds(result);
  const preferredId = selectedParticipantByScenario[scenario.key] || details?.participant;
  const selectedId = participantIds.includes(preferredId) ? preferredId : participantIds[0] || "";
  selectedParticipantByScenario[scenario.key] = selectedId;
  renderParticipantSelect(participantIds, selectedId, details?.participant);

  const baselinePath = result?.baseline?.worker_paths?.[selectedId] || [];
  const adaptedPath = result?.agent_result?.worker_paths?.[selectedId] || [];
  const routeLength = Math.max(baselinePath.length, adaptedPath.length, 1);
  const progress = $("#routeProgress");
  progress.max = String(routeLength - 1);
  progress.value = String(playbackStep < 0 ? routeLength - 1 : Math.min(playbackStep, routeLength - 1));
  $("#routeProgressLabel").textContent = playbackStep < 0 ? `Full route · ${routeLength} stops` : `Step ${playbackStep + 1} / ${routeLength}`;
  $("#defaultMetrics").textContent = formatMetrics(result.baseline, false);
  $("#instructionMetrics").textContent = formatMetrics(result.agent_result, true);

  const targetInfo = getTargetInfo(result, result.gridInfo, scenario);
  renderScenarioLegend(details);
  const dimensions = getGridDimensions(baselinePath, adaptedPath, targetInfo.displayTargets);
  $("#defaultTrajectory").innerHTML = createTrajectorySvg(baselinePath, dimensions, targetInfo, "baseline");
  $("#instructionTrajectory").innerHTML = createTrajectorySvg(adaptedPath, dimensions, targetInfo, "adapted");
  const overlayExplanation = targetInfo.targets.length
    ? `${targetInfo.targets.length} highlighted grid cells show the scenario target.`
    : "No target cells are available for this scenario.";
  $("#demoNote").textContent = `${displayParticipantId(selectedId)} is shown on both maps. ${overlayExplanation} ${playbackStep < 0 ? "Compare the complete routes, or press Play route to reveal the change step by step." : "The amber marker shows the current replay step."}`;
  renderEvents(buildEvents(selectedId, baselinePath, adaptedPath, targetInfo));
}

function renderParticipantSelect(participantIds, selectedId, highlightedId) {
  const select = $("#participantSelect");
  select.innerHTML = "";
  participantIds.forEach((workerId) => {
    const option = document.createElement("option");
    option.value = workerId;
    option.textContent = workerId === highlightedId ? `${displayParticipantId(workerId)} (case focus)` : displayParticipantId(workerId);
    select.appendChild(option);
  });
  select.value = selectedId;
}

function formatMetrics(record, isAdapted) {
  const metrics = isAdapted ? record?.metrics : record;
  if (!metrics) return "";
  const coverage = metrics.covered_count ?? "–";
  const objective = metrics.objective ?? "–";
  const cost = metrics.cost ?? metrics.total_cost ?? "–";
  return `Coverage ${coverage} · Utility ${objective} · Cost ${cost}`;
}

function getGridDimensions(...paths) {
  const points = paths.flat().filter((item) => Array.isArray(item) && Number.isFinite(item[0]) && Number.isFinite(item[1]));
  const maxX = Math.max(15, ...points.map((point) => point[0]));
  const maxY = Math.max(15, ...points.map((point) => point[1]));
  return { cols: maxX + 1, rows: maxY + 1 };
}

function createTrajectorySvg(path, dimensions, targetInfo, routeType) {
  const { cols, rows } = dimensions;
  const size = 480;
  const padding = 22;
  const cell = (size - padding * 2) / Math.max(cols, rows);
  const width = cols * cell;
  const height = rows * cell;
  const xOffset = (size - width) / 2;
  const yOffset = (size - height) / 2;
  const visiblePath = playbackStep < 0 ? path : path.slice(0, playbackStep + 1);
  const point = ([x, y]) => [xOffset + (x + 0.5) * cell, yOffset + (rows - y - 0.5) * cell];
  const pointList = visiblePath.map((item) => point(item).join(",")).join(" ");
  const color = routeType === "adapted" ? "#1769aa" : "#7d8da4";
  const targetColors = {
    area_blocked: "#e84a5f",
    mid_path_visiting: "#ff8c00",
    priority_area: "#00a087",
    high_crime: "#9c2c3a",
    land_use: "#5a8f29",
    low_economic: "#6d5bd0",
  };
  const targetColor = targetColors[targetInfo.gridType] || "#f59e0b";
  const grid = [];
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      grid.push(`<rect x="${xOffset + col * cell}" y="${yOffset + row * cell}" width="${cell}" height="${cell}" fill="${(row + col) % 2 ? "#f8fafc" : "#f1f5f9"}" stroke="#dbe4ee" stroke-width="0.65"/>`);
    }
  }
  const targetCells = targetInfo.displayTargets
    .map(([x, y]) => `<rect x="${xOffset + x * cell + 2}" y="${yOffset + (rows - y - 1) * cell + 2}" width="${Math.max(cell - 4, 2)}" height="${Math.max(cell - 4, 2)}" rx="2" fill="${targetColor}" fill-opacity="0.28" stroke="${targetColor}" stroke-width="1.5"/>`)
    .join("");
  const start = visiblePath[0] ? point(visiblePath[0]) : null;
  const current = visiblePath.length ? point(visiblePath[visiblePath.length - 1]) : null;
  const end = playbackStep < 0 && path.length ? point(path[path.length - 1]) : null;
  const semanticLabel = "Highlighted cells represent the scenario requirement.";

  return `<svg viewBox="0 0 ${size} ${size}" aria-label="${semanticLabel}"><title>${semanticLabel}</title>${grid.join("")}${targetCells}${pointList ? `<polyline points="${pointList}" fill="none" stroke="#ffffff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/><polyline points="${pointList}" fill="none" stroke="${color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>` : ""}${start ? `<circle cx="${start[0]}" cy="${start[1]}" r="5.5" fill="#fff" stroke="#1f2937" stroke-width="2"/>` : ""}${end ? `<rect x="${end[0] - 4.5}" y="${end[1] - 4.5}" width="9" height="9" fill="${color}" stroke="#fff" stroke-width="1.5"/>` : ""}${current && playbackStep >= 0 ? `<circle cx="${current[0]}" cy="${current[1]}" r="6" fill="#f59e0b" stroke="#fff" stroke-width="2.5"/>` : ""}</svg>`;
}

function sameCell(a, b) {
  return a && b && a[0] === b[0] && a[1] === b[1];
}

function describeCell(cell) {
  return cell ? `(${cell[0]}, ${cell[1]})` : "the recorded route start";
}

function buildEvents(participantId, baselinePath, adaptedPath, targetInfo) {
  const firstDifference = Math.max(0, baselinePath.findIndex((point, index) => !sameCell(point, adaptedPath[index])));
  const targetHit = targetInfo.targets.length
    ? adaptedPath.findIndex((point) => targetInfo.targets.some((target) => sameCell(point, target)))
    : -1;
  const avoided = targetInfo.type === "area_blocked" && targetInfo.targets.length
    ? !adaptedPath.some((point) => targetInfo.targets.some((target) => sameCell(point, target)))
    : null;
  const events = [
    { step: 0, title: "Requirement received", text: `${targetInfo.type.replaceAll("_", " ")}: ${targetInfo.description}.` },
    { step: 0, title: "Original plan", text: `${displayParticipantId(participantId)} starts at ${describeCell(baselinePath[0])}.` },
    { step: firstDifference, title: "Route refinement", text: `The adapted route first differs at step ${firstDifference + 1}.` },
  ];
  if (targetHit >= 0) {
    events.push({ step: targetHit, title: "Requirement addressed", text: `The adapted route reaches a highlighted cell at step ${targetHit + 1}.` });
  } else if (avoided !== null) {
    events.push({ step: Math.max(adaptedPath.length - 1, 0), title: "Requirement addressed", text: avoided ? "The adapted route avoids every highlighted blocked cell." : "A highlighted blocked cell remains on the route." });
  } else {
    events.push({ step: Math.max(adaptedPath.length - 1, 0), title: "Adapted plan completed", text: `The adapted route contains ${adaptedPath.length} recorded stops.` });
  }
  return events;
}

function renderEvents(events) {
  const list = $("#eventList");
  const routeLength = Number($("#routeProgress").max) + 1;
  $("#eventSummary").textContent = "Select an event to jump to that step.";
  list.innerHTML = "";
  events.forEach((event) => {
    const item = document.createElement("li");
    item.classList.toggle("active", playbackStep >= 0 && Math.min(event.step, routeLength - 1) === playbackStep);
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = `<strong>${event.title}</strong><span>${event.text}</span>`;
    button.addEventListener("click", () => {
      stopPlayback();
      playbackStep = Math.min(event.step, routeLength - 1);
      renderCurrentCase();
    });
    item.appendChild(button);
    list.appendChild(item);
  });
}

function renderCurrentCase() {
  const scenario = getScenario();
  const result = resultCache[scenario.key];
  if (result) renderCase(result, scenario, scenarioDetails[scenario.key]);
}

function stopPlayback() {
  if (playbackTimer) window.clearInterval(playbackTimer);
  playbackTimer = null;
  const button = $("#playbackButton");
  if (button) {
    button.textContent = "Play route";
    button.setAttribute("aria-pressed", "false");
  }
}

function togglePlayback() {
  if (playbackTimer) {
    stopPlayback();
    return;
  }
  const total = Number($("#routeProgress").max) + 1;
  playbackStep = playbackStep < 0 || playbackStep >= total - 1 ? 0 : playbackStep;
  const button = $("#playbackButton");
  button.textContent = "Pause route";
  button.setAttribute("aria-pressed", "true");
  renderCurrentCase();
  playbackTimer = window.setInterval(() => {
    if (playbackStep >= total - 1) {
      stopPlayback();
      return;
    }
    playbackStep += 1;
    renderCurrentCase();
  }, 450);
}

async function getLogSource(result, scenario, details) {
  if (logSourceCache[scenario.key]) return logSourceCache[scenario.key];
  const source = sourceByScenario[scenario.key];
  const fallback = fallbackLogData[scenario.key];
  if (!source || !result) return fallback || null;
  const problemIdx = result.problem_idx;
  const participants = getParticipantIds(result).map((workerId) => ({
    workerId,
    isHighlighted: workerId === details?.participant,
    path: `data/${source.dir}/problem#${problemIdx}_participant_${workerId}.log`,
  }));
  const logSource = {
    highlightParticipant: details?.participant,
    coordinator: { path: `data/${source.dir}/coordinator#${problemIdx}.log` },
    participants,
  };
  logSourceCache[scenario.key] = logSource;
  return logSource;
}

async function renderLogs(result, scenario, details) {
  const version = ++logRenderVersion;
  const source = await getLogSource(result, scenario, details);
  const viewer = $("#logViewer");
  if (!source || version !== logRenderVersion) return;
  const selectedId = selectedParticipantByScenario[scenario.key];
  const active = activeLogType === "participant"
    ? source.participants.find((participant) => participant.workerId === selectedId) || source.participants[0]
    : source.coordinator;
  viewer.textContent = "Loading trace…";
  const text = await fetchLogText(active?.path);
  if (version !== logRenderVersion) return;
  viewer.textContent = text;
  viewer.scrollTop = 0;
  document.querySelectorAll(".log-tab").forEach((tab) => {
    const activeTab = tab.dataset.logType === activeLogType;
    tab.classList.toggle("active", activeTab);
    tab.setAttribute("aria-selected", String(activeTab));
  });
}

async function fetchLogText(path) {
  if (!path) return "No trace is available for this participant.";
  if (logTextCache[path]) return logTextCache[path];
  const fallback = findFallbackLogByPath(path);
  if (fallback?.content) {
    logTextCache[path] = fallback.content;
    return fallback.content;
  }
  try {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const text = await response.text();
    logTextCache[path] = text;
    return text;
  } catch (error) {
    return "No supporting trace file is available for this selection.";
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

function initControls() {
  $("#participantSelect").addEventListener("change", (event) => {
    const scenario = getScenario();
    selectedParticipantByScenario[scenario.key] = event.target.value;
    playbackStep = -1;
    stopPlayback();
    renderCurrentCase();
    renderLogs(resultCache[scenario.key], scenario, scenarioDetails[scenario.key]);
  });
  $("#playbackButton").addEventListener("click", togglePlayback);
  $("#resetPlaybackButton").addEventListener("click", () => {
    stopPlayback();
    playbackStep = -1;
    renderCurrentCase();
  });
  $("#routeProgress").addEventListener("input", (event) => {
    stopPlayback();
    playbackStep = Number(event.target.value);
    renderCurrentCase();
  });
  document.querySelectorAll(".log-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeLogType = tab.dataset.logType || "coordinator";
      const scenario = getScenario();
      renderLogs(resultCache[scenario.key], scenario, scenarioDetails[scenario.key]);
    });
  });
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
      group.querySelectorAll(".detail-tab").forEach((item) => item.classList.toggle("active", item === tab));
      group.querySelectorAll(".detail-pane").forEach((pane) => pane.classList.toggle("active", pane.id === tab.dataset.tabTarget));
    });
  });
}

function init() {
  if (!demoData || !demoData.scenarios?.length) {
    $("#scenarioTitle").textContent = "Demo data is unavailable";
    return;
  }
  initControls();
  initDetailPanels();
  renderDemo();
}

window.addEventListener("load", init);
window.addEventListener("beforeunload", stopPlayback);
