const demoData = window.MAPUS_DEMO_DATA;
const participantEvidence = window.MAPUS_PARTICIPANT_EVIDENCE || {};

const TIME_MIN = 0;
const TIME_MAX = 15;
const HIGHLIGHT_COLORS = ["#d1495b", "#1769aa", "#00866f", "#a25ddc", "#c27114", "#3d6fcb"];

let activeScenario = null;
let selectedEvidenceWorkerId = null;
let playbackTime = TIME_MIN;
let replayPhase = "overview";
let playbackTimer = null;
let renderVersion = 0;
let populationSummarySignature = "";
let currentScene = null;
let gridInfoPromise = null;
let overviewPromise = null;

const resultCache = {};

const scenarioDetails = {
  area_blocked: {
    description: "Cells [2, 15] and [13, 7] are blocked; reroute around them.",
    legendText: "blocked cells",
    legendColor: "#E84A5F",
  },
  mid_path_visiting: {
    description: "P6011 must pass through [6, 14] and [8, 14].",
    legendText: "required visit cells",
    legendColor: "#FF8C00",
  },
  priority_area: {
    description: "Increase sensing in cells [5, 10] and [11, 2].",
    legendText: "priority cells",
    legendColor: "#00A087",
  },
  "high-crime": {
    description: "Increase sensing in high-crime areas.",
    legendText: "high-crime target cells",
    legendColor: "#9C2C3A",
  },
  "land-use": {
    description: "Increase sensing in high-vegetation areas.",
    legendText: "vegetation target cells",
    legendColor: "#5A8F29",
  },
  "low-economic": {
    description: "Increase sensing in low-economic areas.",
    legendText: "low-economic target cells",
    legendColor: "#6D5BD0",
  },
};

const sourceByScenario = {
  area_blocked: { dir: "area_blocked", baselineRun: "case-1_20260603_143927" },
  mid_path_visiting: { dir: "mid_path_visiting", baselineRun: "case-1_20260603_143927" },
  priority_area: { dir: "priority_area", baselineRun: "case-1_20260603_143927" },
  "high-crime": { dir: "high_crime", baselineRun: "case-6_20260603_152041" },
  "land-use": { dir: "land_use", baselineRun: "case-1_20260603_143927" },
  "low-economic": { dir: "low_economic", baselineRun: "case-3_20260603_150029" },
};

function $(selector) {
  return document.querySelector(selector);
}

function displayParticipantId(workerId) {
  return String(workerId || "").replace(/-\d{8}$/, "");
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
    fetchJson(`data/baseline/${source.baselineRun}/result.json`),
    getGridInfo(),
  ]);
  if (refinementResult.problem_idx !== baselineRun.problem_idx) {
    throw new Error(`Baseline problem id does not match ${scenario.key}`);
  }

  const result = { ...refinementResult, baseline: baselineRun.agent_result, gridInfo };
  resultCache[scenario.key] = result;
  return result;
}

function getOverview() {
  if (!overviewPromise) {
    const source = sourceByScenario.area_blocked;
    overviewPromise = fetchJson(`data/baseline/${source.baselineRun}/result.json`);
  }
  return overviewPromise;
}

function getTargetInfo(result, scenario) {
  const gridType = scenario.key.replaceAll("-", "_");
  const entry = result.gridInfo?.find((item) => item.type === gridType);
  const targets = (entry?.position || [])
    .filter((cell) => Array.isArray(cell) && cell.length >= 2)
    .map(([x, y]) => [Number(x), Number(y)]);
  return { gridType, targets };
}

function makeTimeMap(path) {
  return new Map(path.map(([x, y, time]) => [time, [x, y, time]]));
}

const FIXED_HIGHLIGHT_PARTICIPANTS = {
  mid_path_visiting: "6011-20080208",
};

function countTargetVisits(path, targetCells) {
  const targetSet = new Set(targetCells.map(([x, y]) => `${x},${y}`));
  return path.reduce((count, [x, y]) => count + Number(targetSet.has(`${x},${y}`)), 0);
}

function getSelectionRule(gridType) {
  if (gridType === "area_blocked") {
    return {
      label: "baseline visits blocked cells → refined route avoids them",
      matches: (item) => item.baselineHits > 0 && item.refinedHits === 0,
      rank: (item) => item.baselineHits * 100 + item.score,
    };
  }
  if (gridType === "high_crime") {
    return {
      label: "refined route increases high-crime target visits",
      matches: (item) => item.refinedHits > item.baselineHits,
      rank: (item) => (item.refinedHits - item.baselineHits) * 100 + item.score,
    };
  }
  if (gridType === "mid_path_visiting") {
    return {
      label: "specified participant P6011 increases required-cell visits",
      matches: (item) => item.workerId === FIXED_HIGHLIGHT_PARTICIPANTS.mid_path_visiting && item.refinedHits > item.baselineHits,
      rank: (item) => (item.refinedHits - item.baselineHits) * 100 + item.score,
    };
  }
  return {
    label: "refined route increases target-cell visits",
    matches: (item) => item.refinedHits > item.baselineHits,
    rank: (item) => (item.refinedHits - item.baselineHits) * 100 + item.score,
  };
}

function comparePopulations(baselinePaths, refinedPaths, targetInfo) {
  const baselineIds = Object.keys(baselinePaths);
  const refinedIds = Object.keys(refinedPaths);
  const refinedSet = new Set(refinedIds);
  const baselineSet = new Set(baselineIds);
  const commonIds = baselineIds.filter((id) => refinedSet.has(id));
  const baselineOnly = baselineIds.filter((id) => !refinedSet.has(id));
  const refinedOnly = refinedIds.filter((id) => !baselineSet.has(id));
  const selectionRule = getSelectionRule(targetInfo.gridType);
  const comparisons = commonIds.map((workerId) => {
    const baselinePath = baselinePaths[workerId];
    const refinedPath = refinedPaths[workerId];
    const baselineByTime = makeTimeMap(baselinePath);
    const refinedByTime = makeTimeMap(refinedPath);
    const sharedTimes = [...baselineByTime.keys()].filter((time) => refinedByTime.has(time)).sort((a, b) => a - b);
    const changed = sharedTimes.filter((time) => {
      const [bx, by] = baselineByTime.get(time);
      const [rx, ry] = refinedByTime.get(time);
      return bx !== rx || by !== ry;
    });
    const distances = changed.map((time) => {
      const [bx, by] = baselineByTime.get(time);
      const [rx, ry] = refinedByTime.get(time);
      return Math.abs(bx - rx) + Math.abs(by - ry);
    });
    const changedRatio = sharedTimes.length ? changed.length / sharedTimes.length : 0;
    const meanDistance = distances.length ? distances.reduce((sum, distance) => sum + distance, 0) / distances.length / 30 : 0;
    return {
      workerId,
      changedSteps: changed.length,
      firstChangedTime: changed[0] ?? null,
      baselineHits: countTargetVisits(baselinePath, targetInfo.targets),
      refinedHits: countTargetVisits(refinedPath, targetInfo.targets),
      score: changedRatio * 0.7 + meanDistance * 0.3,
      composition: "shared",
    };
  });
  baselineOnly.forEach((workerId) => comparisons.push({
    workerId,
    changedSteps: 0,
    firstChangedTime: null,
    baselineHits: countTargetVisits(baselinePaths[workerId], targetInfo.targets),
    refinedHits: 0,
    score: 0,
    composition: "baseline-only",
  }));
  refinedOnly.forEach((workerId) => comparisons.push({
    workerId,
    changedSteps: 0,
    firstChangedTime: null,
    baselineHits: 0,
    refinedHits: countTargetVisits(refinedPaths[workerId], targetInfo.targets),
    score: 0,
    composition: "refined-only",
  }));

  const significant = comparisons
    .filter((item) => selectionRule.matches(item))
    .sort((a, b) => selectionRule.rank(b) - selectionRule.rank(a) || b.score - a.score || a.workerId.localeCompare(b.workerId))
    .slice(0, 6)
    .map((item, index) => ({ ...item, color: HIGHLIGHT_COLORS[index] }));
  return { baselineIds, refinedIds, commonIds, baselineOnly, refinedOnly, significant, selectionRule };
}

function renderScenarioList() {
  const list = $("#scenarioList");
  list.innerHTML = "";
  demoData.scenarios.forEach((scenario) => {
    const button = document.createElement("button");
    const active = activeScenario?.key === scenario.key;
    button.className = `scenario-button${active ? " active" : ""}`;
    button.type = "button";
    button.setAttribute("aria-pressed", String(active));
    button.setAttribute("aria-label", `${scenario.label}: ${scenarioDetails[scenario.key].description}`);
    button.title = scenarioDetails[scenario.key].description;
    button.innerHTML = `<strong>${scenario.label}</strong>`;
    button.addEventListener("click", () => selectScenario(scenario));
    list.appendChild(button);
  });
}

async function renderOverview() {
  const version = ++renderVersion;
  activeScenario = null;
  currentScene = null;
  selectedEvidenceWorkerId = null;
  renderScenarioList();
  $("#scenarioTitle").textContent = "Baseline route generation";
  $("#scenarioSubtitle").textContent = "All baseline participant trajectories unfold over global time. Select a requirement to start the refined replay.";
  $("#scenarioLegend").hidden = true;
  $("#refinedMapTitle").textContent = "Select a requirement";
  $("#defaultTrajectory").textContent = "Loading baseline trajectories…";
  $("#instructionTrajectory").textContent = "Waiting for a requirement…";
  $("#eventList").innerHTML = "";
  $("#evidenceViewer").innerHTML = `<p class="evidence-empty">Select a requirement, then choose an affected participant above.</p>`;
  $("#evidenceMeta").textContent = "Participant-level responses are available after selecting a requirement.";

  try {
    const baselineRun = await getOverview();
    if (version !== renderVersion) return;
    currentScene = {
      mode: "overview",
      baselinePaths: baselineRun.agent_result.worker_paths,
      refinedPaths: {},
      population: null,
      targetInfo: { targets: [], gridType: "" },
    };
    playbackTime = TIME_MAX;
    replayPhase = "overview";
    renderPopulationScene();
    stopPlayback();
  } catch (error) {
    if (version !== renderVersion) return;
    $("#defaultTrajectory").textContent = "Baseline trajectories unavailable.";
    console.error(error);
  }
}

async function selectScenario(scenario) {
  stopPlayback();
  const version = ++renderVersion;
  activeScenario = scenario;
  currentScene = null;
  playbackTime = TIME_MIN;
  replayPhase = "baseline";
  renderScenarioList();
  const details = scenarioDetails[scenario.key];
  $("#scenarioTitle").textContent = scenario.label;
  $("#scenarioSubtitle").textContent = details.description;
  renderScenarioLegend(details);
  $("#scenarioLegend").hidden = false;
  $("#refinedMapTitle").textContent = "All refined trajectories";
  $("#defaultTrajectory").textContent = "Loading baseline trajectories…";
  $("#instructionTrajectory").textContent = "Loading target cells and refined trajectories…";
  $("#eventList").innerHTML = "";

  try {
    const result = await getScenarioResult(scenario);
    if (version !== renderVersion) return;
    const baselinePaths = result.baseline.worker_paths || {};
    const refinedPaths = result.agent_result?.worker_paths || {};
    const targetInfo = getTargetInfo(result, scenario);
    const population = comparePopulations(baselinePaths, refinedPaths, targetInfo);
    currentScene = {
      mode: "scenario",
      scenario,
      result,
      baselinePaths,
      refinedPaths,
      population,
      targetInfo,
    };
    selectedEvidenceWorkerId = population.significant[0]?.workerId || null;
    renderPopulationScene();
    startPlayback();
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
  legend.innerHTML = `<span class="scenario-legend-box" style="background: ${details.legendColor}"></span><span>${details.legendText}</span>`;
  legend.setAttribute("aria-label", details.legendText);
}

function renderPopulationScene() {
  if (!currentScene) return;
  const isOverview = currentScene.mode === "overview";
  const { baselinePaths, refinedPaths, population, targetInfo } = currentScene;
  const baselineCount = Object.keys(baselinePaths).length;
  const refinedCount = Object.keys(refinedPaths).length;
  const significantById = new Map((population?.significant || []).map((item) => [item.workerId, item]));
  const displayedHighlights = isOverview ? new Map() : significantById;
  const isReplayPhase = replayPhase === "baseline";
  const baselineDisplayTime = isOverview || isReplayPhase ? playbackTime : TIME_MAX;
  const refinedDisplayTime = isReplayPhase ? playbackTime : TIME_MAX;
  $("#routeProgress").value = String(playbackTime);
  $("#routeProgressLabel").textContent = `Time ${playbackTime} / ${TIME_MAX}`;
  $("#defaultMetrics").textContent = `${baselineCount} baseline routes`;
  $("#instructionMetrics").textContent = isOverview ? "Awaiting requirement" : `${refinedCount} refined routes`;
  $("#defaultTrajectory").innerHTML = createPopulationSvg(
    baselinePaths,
    targetInfo,
    "baseline",
    displayedHighlights,
    !isOverview,
    baselineDisplayTime,
    "highlights",
  );
  $("#instructionTrajectory").classList.toggle("empty", isOverview);
  $("#instructionTrajectory").innerHTML = isOverview
    ? createEmptyGridSvg()
    : createPopulationSvg(refinedPaths, targetInfo, "refined", displayedHighlights, true, refinedDisplayTime, "all");

  if (isOverview) {
    $("#demoNote").textContent = "";
    renderOverviewEvents(baselineCount);
  } else if (isReplayPhase) {
    $("#demoNote").textContent = "";
    renderPopulationEvents(population);
  } else {
    $("#demoNote").textContent = "";
    renderPopulationEvents(population);
  }
}

function createGridSvg(innerContent, label) {
  const size = 480;
  const padding = 22;
  const cell = (size - padding * 2) / 16;
  const grid = [];
  for (let row = 0; row < 16; row += 1) {
    for (let col = 0; col < 16; col += 1) {
      grid.push(`<rect x="${padding + col * cell}" y="${padding + row * cell}" width="${cell}" height="${cell}" fill="${(row + col) % 2 ? "#f8fafc" : "#f1f5f9"}" stroke="#dbe4ee" stroke-width="0.65"/>`);
    }
  }
  return `<svg viewBox="0 0 ${size} ${size}" aria-label="${label}"><title>${label}</title>${grid.join("")}${innerContent}</svg>`;
}

function createEmptyGridSvg() {
  return createGridSvg("<text x=\"240\" y=\"240\" text-anchor=\"middle\" fill=\"#718096\" font-size=\"15\" font-weight=\"700\">Select a requirement</text>", "Empty refined route grid awaiting a requirement");
}

function createPopulationSvg(paths, targetInfo, side, significantById, showTargets, displayTime = playbackTime, animationMode = "none") {
  const size = 480;
  const padding = 22;
  const cell = (size - padding * 2) / 16;
  const point = ([x, y]) => [padding + (x + 0.5) * cell, padding + (15 - y + 0.5) * cell];
  const targets = showTargets
    ? targetInfo.targets.map(([x, y]) => `<rect x="${padding + x * cell + 2}" y="${padding + (15 - y) * cell + 2}" width="${cell - 4}" height="${cell - 4}" rx="2" fill="${targetColor(targetInfo.gridType)}" fill-opacity="0.28" stroke="${targetColor(targetInfo.gridType)}" stroke-width="1.5"/>`).join("")
    : "";
  const background = [];
  const highlighted = [];
  Object.entries(paths).forEach(([workerId, path]) => {
    if (!path.length) return;
    const emphasis = significantById.get(workerId);
    const shouldAnimate = animationMode === "all" || (animationMode === "highlights" && emphasis);
    const routeDisplayTime = shouldAnimate ? displayTime : TIME_MAX;
    const visible = path.filter(([, , time]) => time <= routeDisplayTime);
    if (!visible.length) return;
    const routeEnd = path[path.length - 1];
    const routeComplete = routeDisplayTime >= routeEnd[2];
    const routeAnimating = !routeComplete;
    const coords = visible.map((cellPoint) => point(cellPoint).join(",")).join(" ");
    const current = routeAnimating ? visible.find(([, , time]) => time === routeDisplayTime) : null;
    const layer = emphasis ? highlighted : background;
    const color = emphasis?.color || "#7d8da4";
    const opacity = emphasis ? "0.95" : "0.42";
    const width = emphasis ? 4.4 : 2;
    const groupContent = [];
    if (visible.length > 1) {
      groupContent.push(`<polyline points="${coords}" fill="none" stroke="transparent" stroke-width="${width + 14}" stroke-linecap="round" stroke-linejoin="round"/>`);
      if (emphasis) groupContent.push(`<polyline points="${coords}" fill="none" stroke="#ffffff" stroke-width="${width + 3}" stroke-opacity="0.88" stroke-linecap="round" stroke-linejoin="round"/>`);
      groupContent.push(`<polyline points="${coords}" fill="none" stroke="${color}" stroke-width="${width}" stroke-opacity="${opacity}" stroke-linecap="round" stroke-linejoin="round"${emphasis && side === "baseline" ? " stroke-dasharray=\"7 4\"" : ""}/>`);
    }
    const [startX, startY] = point(path[0]);
    const markerRadius = emphasis ? 4.2 : 2.4;
    groupContent.push(`<circle cx="${startX}" cy="${startY}" r="${markerRadius}" fill="#ffffff" stroke="${color}" stroke-width="${emphasis ? 2 : 1.1}"/>`);
    if (routeComplete) {
      const [endX, endY] = point(routeEnd);
      const markerSize = emphasis ? 7.6 : 4.6;
      groupContent.push(`<rect x="${endX - markerSize / 2}" y="${endY - markerSize / 2}" width="${markerSize}" height="${markerSize}" rx="1" fill="${color}" stroke="#ffffff" stroke-width="${emphasis ? 1.6 : 0.8}"/>`);
    }
    if (current) {
      const [currentX, currentY] = point(current);
      groupContent.push(`<circle cx="${currentX}" cy="${currentY}" r="${emphasis ? 5.2 : 2.8}" fill="#f59e0b" stroke="#ffffff" stroke-width="${emphasis ? 1.8 : 1}"/>`);
    }
    layer.push(`<g data-worker="${workerId}" data-side="${side}" data-emphasis="${emphasis ? "1" : "0"}" data-color="${color}">${groupContent.join("")}</g>`);
  });
  const label = showTargets
    ? `${side === "baseline" ? "Baseline" : "Refined"} participant trajectories through time ${displayTime} with requirement target cells.`
    : `Baseline participant trajectories through time ${displayTime}.`;
  return createGridSvg(`${targets}${background.join("")}${highlighted.join("")}`, label);
}

function targetColor(gridType) {
  return {
    area_blocked: "#e84a5f",
    mid_path_visiting: "#ff8c00",
    priority_area: "#00a087",
    high_crime: "#9c2c3a",
    land_use: "#5a8f29",
    low_economic: "#6d5bd0",
  }[gridType] || "#f59e0b";
}

function renderOverviewEvents(baselineCount) {
  populationSummarySignature = "";
  $("#eventSummary").textContent = "The right map remains intentionally empty until a requirement is selected.";
  $("#eventList").innerHTML = `<li><strong>Baseline population</strong><span>${baselineCount} complete participant routes are shown with their start and end markers.</span></li><li><strong>Choose a requirement</strong><span>Select a highlighted participant card after choosing a case to inspect its response.</span></li>`;
  $("#evidenceTitle").textContent = "Participant response";
  $("#evidenceMeta").textContent = "Select a requirement, then choose an affected participant above.";
  $("#evidenceViewer").innerHTML = `<p class="evidence-empty">Participant-level responses will appear here after you select a case and an affected participant.</p>`;
}

function participantCompositionLabel(item) {
  if (item.composition === "baseline-only") return "Baseline-only participant";
  if (item.composition === "refined-only") return "Refined-only participant";
  return "Shared participant";
}

function renderParticipantEvidence(item) {
  const scenarioKey = currentScene?.scenario?.key?.replaceAll("-", "_");
  const evidence = participantEvidence[scenarioKey] || {};
  const entry = evidence.participants?.[item.workerId] || evidence.fallback || {
    title: "Requirement response",
    detail: "The route is re-evaluated against the selected sensing requirement and the trip's feasibility constraints.",
  };
  const direction = item.refinedHits > item.baselineHits ? "increased" : "reduced";
  const routeOutcome = item.composition === "baseline-only"
    ? "I am not retained in the refined population because my fixed trip cannot satisfy the updated requirement."
    : item.composition === "refined-only"
      ? "I am introduced in the refined population because my route contributes to the updated requirement."
      : "I remain in the refined population with an updated route.";
  $("#evidenceTitle").textContent = `P${displayParticipantId(item.workerId)} · ${entry.title}`;
  $("#evidenceMeta").textContent = `${participantCompositionLabel(item)} · selected from the population-change summary.`;
  $("#evidenceViewer").innerHTML = `<div class="evidence-stat"><span>MY OBSERVED TARGET VISITS</span><strong>${item.baselineHits} Default → ${item.refinedHits} Refined</strong></div><div class="evidence-copy"><p>${entry.detail}</p><p>${routeOutcome} My target-cell visits ${direction} by ${Math.abs(item.refinedHits - item.baselineHits)} in the displayed route data.</p></div><p class="evidence-source">Narrative prepared from the participant trace where available and the displayed route comparison.</p>`;
}

function renderPopulationEvents(population, force = false) {
  const { commonIds, baselineOnly, refinedOnly, significant, selectionRule } = population;
  const signature = [
    currentScene?.scenario?.key,
    commonIds.length,
    baselineOnly.length,
    refinedOnly.length,
    significant.map((item) => `${item.workerId}:${item.baselineHits}:${item.refinedHits}:${item.composition}`).join("|"),
  ].join(";");
  if (!force && populationSummarySignature === signature) return;
  populationSummarySignature = signature;
  $("#eventSummary").textContent = `${commonIds.length} directly comparable routes · ${baselineOnly.length} baseline-only · ${refinedOnly.length} refined-only. Rule: ${selectionRule.label}.`;
  if (!significant.some((item) => item.workerId === selectedEvidenceWorkerId)) {
    selectedEvidenceWorkerId = significant[0]?.workerId || null;
  }
  const cards = significant.map((item) => {
    const active = item.workerId === selectedEvidenceWorkerId;
    return `<li class="${active ? "active" : ""}"><button type="button" data-evidence-worker="${item.workerId}" aria-pressed="${active}"><strong><i class="route-swatch" style="background:${item.color}"></i>P${displayParticipantId(item.workerId)}</strong><span>${participantCompositionLabel(item)} · target visits: ${item.baselineHits} default → ${item.refinedHits} refined${item.firstChangedTime !== null ? ` · first route change t=${item.firstChangedTime}` : ""}</span></button></li>`;
  });
  if (!cards.length) {
    $("#eventList").innerHTML = `<li><strong>No matching route</strong><span>No route satisfies: ${selectionRule.label}.</span></li>`;
    $("#evidenceViewer").textContent = "No participant response is available for this requirement.";
    return;
  }
  $("#eventList").innerHTML = cards.join("");
  renderParticipantEvidence(significant.find((item) => item.workerId === selectedEvidenceWorkerId));
}

function playbackDelay() {
  return 360;
}

function schedulePlaybackStep() {
  playbackTimer = window.setTimeout(() => {
    if (playbackTime < TIME_MAX) {
      playbackTime += 1;
      renderPopulationScene();
      schedulePlaybackStep();
      return;
    }
    if (currentScene?.mode === "scenario" && replayPhase === "baseline") {
      replayPhase = "comparison";
      renderPopulationScene();
    }
    stopPlayback();
  }, playbackDelay());
}

function startPlayback() {
  stopPlayback(false);
  const button = $("#playbackButton");
  button.textContent = "Pause replay";
  button.setAttribute("aria-pressed", "true");
  schedulePlaybackStep();
}

function stopPlayback(resetLabel = true) {
  if (playbackTimer) window.clearTimeout(playbackTimer);
  playbackTimer = null;
  const button = $("#playbackButton");
  if (button && resetLabel) {
    button.textContent = "Play replay";
    button.setAttribute("aria-pressed", "false");
  }
}

function restartReplay() {
  playbackTime = TIME_MIN;
  replayPhase = currentScene?.mode === "scenario" ? "baseline" : "overview";
  startPlayback();
  renderPopulationScene();
}

function togglePlayback() {
  if (playbackTimer) {
    stopPlayback();
    return;
  }
  if (playbackTime >= TIME_MAX) {
    replayPhase = currentScene?.mode === "scenario" ? "baseline" : "overview";
    playbackTime = TIME_MIN;
  }
  startPlayback();
  renderPopulationScene();
}

function initRouteTooltip() {
  let tooltip = document.getElementById("routeTooltip");
  let suppressUntilPointerMoves = false;
  let lastPointerPosition = null;
  let activeMap = null;
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.id = "routeTooltip";
    tooltip.className = "route-tooltip";
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
  }
  const hideTooltip = () => {
    activeMap = null;
    tooltip.hidden = true;
  };
  const isMapInViewport = (map) => {
    const rect = map.getBoundingClientRect();
    return rect.bottom > 0 && rect.right > 0 && rect.top < window.innerHeight && rect.left < window.innerWidth;
  };
  const dismissForScroll = () => {
    suppressUntilPointerMoves = true;
    hideTooltip();
  };
  // `scroll` does not bubble, so listen on both roots. This also covers pages
  // whose scrolling element changes with responsive layout.
  window.addEventListener("scroll", dismissForScroll, { capture: true, passive: true });
  document.addEventListener("scroll", dismissForScroll, { capture: true, passive: true });
  window.addEventListener("resize", hideTooltip, { passive: true });
  document.getElementById("demo")?.addEventListener("pointerleave", () => {
    hideTooltip();
  });
  const pointerMoved = (event) => {
    const moved = !lastPointerPosition
      || event.clientX !== lastPointerPosition.x
      || event.clientY !== lastPointerPosition.y;
    lastPointerPosition = { x: event.clientX, y: event.clientY };
    if (moved) suppressUntilPointerMoves = false;
    return moved;
  };

  const maps = ["defaultTrajectory", "instructionTrajectory"];
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (activeMap === entry.target && !entry.isIntersecting) hideTooltip();
      });
    });
    maps.forEach((id) => {
      const map = document.getElementById(id);
      if (map) observer.observe(map);
    });
  }
  maps.forEach((id) => {
    const map = document.getElementById(id);
    if (!map) return;
    map.addEventListener("pointerover", (event) => {
      const moved = pointerMoved(event);
      if (!isMapInViewport(map) || (suppressUntilPointerMoves && !moved)) {
        hideTooltip();
        return;
      }
      const group = event.target.closest ? event.target.closest("[data-worker]") : null;
      if (!group || !map.contains(group)) {
        hideTooltip();
        return;
      }
      const workerId = group.getAttribute("data-worker");
      const side = group.getAttribute("data-side");
      const color = group.getAttribute("data-color") || "#7d8da4";
      tooltip.innerHTML = `<strong><i class="route-tooltip-swatch" style="background:${color}"></i>P${displayParticipantId(workerId)}</strong><span>${side === "baseline" ? "Default route" : "Refined route"}</span>`;
      tooltip.hidden = false;
      activeMap = map;
      updateTooltipPosition(event, map);
    });
    map.addEventListener("pointermove", (event) => {
      const moved = pointerMoved(event);
      if (suppressUntilPointerMoves && !moved) return;
      if (!isMapInViewport(map)) {
        hideTooltip();
        return;
      }
      if (!tooltip.hidden) updateTooltipPosition(event, map);
    });
    map.addEventListener("pointerout", (event) => {
      const group = event.target.closest ? event.target.closest("[data-worker]") : null;
      const related = event.relatedTarget;
      if (related && group && group.contains(related)) return;
      hideTooltip();
    });
  });
}

function updateTooltipPosition(event) {
  const tooltip = document.getElementById("routeTooltip");
  if (!tooltip) return;
  const offset = 12;
  const width = tooltip.offsetWidth || 120;
  const height = tooltip.offsetHeight || 48;
  const pointerX = event.pageX;
  const pointerY = event.pageY;
  const viewportRight = window.scrollX + window.innerWidth;
  const viewportBottom = window.scrollY + window.innerHeight;
  const left = pointerX + offset + width > viewportRight
    ? pointerX - offset - width
    : pointerX + offset;
  const top = pointerY + offset + height > viewportBottom
    ? pointerY - offset - height
    : pointerY + offset;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

function initControls() {
  $("#playbackButton").addEventListener("click", togglePlayback);
  $("#resetPlaybackButton").addEventListener("click", restartReplay);
  $("#routeProgress").addEventListener("input", (event) => {
    stopPlayback();
    playbackTime = Number(event.target.value);
    renderPopulationScene();
  });
  $("#eventList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-evidence-worker]");
    if (!button || currentScene?.mode !== "scenario") return;
    selectedEvidenceWorkerId = button.dataset.evidenceWorker;
    renderPopulationEvents(currentScene.population, true);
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

  document.querySelectorAll(".detail-tabs").forEach((tabList) => {
    const tabs = tabList.querySelectorAll(".detail-tab");
    tabs.forEach((tab) => {
      tab.setAttribute("aria-controls", tab.dataset.tabTarget);
      tab.setAttribute("aria-pressed", String(tab.classList.contains("active")));
    });

    tabList.addEventListener("click", (event) => {
      const button = event.target.closest(".detail-tab");
      if (!button || !tabList.contains(button)) return;

      const content = tabList.closest(".details-content");
      const target = document.getElementById(button.dataset.tabTarget);
      if (!content || !target || !content.contains(target)) return;

      tabs.forEach((tab) => {
        tab.classList.toggle("active", tab === button);
        tab.setAttribute("aria-pressed", String(tab === button));
      });
      content.querySelectorAll(".detail-pane").forEach((pane) => {
        pane.classList.toggle("active", pane === target);
      });
    });
  });
}

function init() {
  initDetailPanels();
  if (!demoData?.scenarios?.length) {
    $("#scenarioTitle").textContent = "Demo data is unavailable";
    return;
  }
  initControls();
  initRouteTooltip();
  renderOverview();
}

window.addEventListener("load", init);
window.addEventListener("beforeunload", () => stopPlayback(false));
