/* Linked player timeline (D3 v7).
 *
 * Four panels on one shared time axis:
 *   1. Recent form: minutes per appearance (bars) and the mean over the last
 *      five appearances (line), the window the combined model sees.
 *   2. Recent-form contribution: how much the recent-form features moved the
 *      combined model's prediction at each valuation date (LightGBM: sum of
 *      TreeSHAP values; Ridge: sum of coefficient x standardized value).
 *   3. Recorded valuation: market value as a step line; dots mark the
 *      irregular Transfermarkt updates.
 *   4. Prediction residual: observed − predicted change in log value for the
 *      long-term and combined models, plotted when the next valuation becomes
 *      known.
 *
 * Listens for "playerselect" and "learnerchange" events from heatmap.js.
 * Player data is loaded on demand from viz/data/timeline/shard_NN.js.
 */
(function () {
  "use strict";

  const DATA = window.HEATMAP_DATA;
  const meta = DATA.meta;
  const tmeta = meta.timeline;
  const ORIGIN = new Date(`${tmeta.origin}T00:00:00`);
  const TEST_START = new Date(`${meta.testStart}T00:00:00`);
  // Calendar-day offset; a fixed 24 h step would land on the previous day
  // after a daylight-saving change.
  const toDate = (day) => d3.timeDay.offset(ORIGIN, day);
  const modelIndex = (name) => 3 + tmeta.predictionModels.indexOf(name);
  const contribIndex = (learner) => {
    const i = (tmeta.contributionModels || []).indexOf(`${learner}_combined`);
    return i < 0 ? null : 3 + tmeta.predictionModels.length + i;
  };
  const CONTRIB_LABEL = { lgbm: "SHAP sum", ridge: "coefficient × value" };

  const COLORS = {
    combined: "#2a78d6", // categorical slot 1
    long: "#eb6834", // categorical slot 2
    minutes: "#c3c2b7",
    form: "#0b0b0b",
    value: "#52514e",
    grid: "#e1e0d9",
    muted: "#898781",
    testBand: "#f4f3f0",
  };

  const state = { playerId: null, learner: meta.learners[0], record: null };

  const fmtDate = d3.timeFormat("%-d %b %Y");
  const fmtShort = d3.timeFormat("%-d %b %y");
  const fmtEuro = (v) => {
    if (v == null) return "–";
    if (v >= 1e6) return `€${d3.format(".3~")(v / 1e6)}m`;
    if (v >= 1e3) return `€${d3.format(".3~")(v / 1e3)}k`;
    return `€${v}`;
  };
  const fmtSigned = (v, digits = 3) =>
    `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(digits)}`;

  // ---------- shard loading ----------

  const shardCache = new Map();
  function loadShard(key) {
    if (window.TIMELINE_SHARDS && window.TIMELINE_SHARDS[key]) {
      return Promise.resolve(window.TIMELINE_SHARDS[key]);
    }
    if (shardCache.has(key)) return shardCache.get(key);
    const promise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `data/timeline/shard_${String(key).padStart(2, "0")}.js`;
      script.onload = () => resolve(window.TIMELINE_SHARDS[key]);
      script.onerror = () => reject(new Error(`Could not load timeline shard ${key}`));
      document.head.appendChild(script);
    });
    shardCache.set(key, promise);
    return promise;
  }

  // ---------- layout ----------

  const root = d3.select("#timeline");
  const header = root.append("div").attr("class", "timeline-header");
  const titleBlock = header.append("div");
  const kicker = titleBlock.append("p").attr("class", "detail-kicker");
  const title = titleBlock.append("h2").attr("class", "detail-title");
  const subtitle = titleBlock.append("p").attr("class", "section-note");

  const search = header.append("div").attr("class", "timeline-search");
  search.append("label").attr("for", "player-search").text("Find a player");
  const input = search.append("input")
    .attr("id", "player-search").attr("type", "search").attr("list", "player-options")
    .attr("placeholder", "Type a name…").attr("autocomplete", "off");
  const datalist = search.append("datalist").attr("id", "player-options");
  const nameToId = new Map();
  Object.entries(DATA.players.players).forEach(([id, p]) => {
    const key = `${p.name} (${p.subPosition || "?"}, ${p.league || "?"})`;
    nameToId.set(key, Number(id));
  });
  datalist.selectAll("option").data(Array.from(nameToId.keys()).sort(d3.ascending))
    .join("option").attr("value", (d) => d);
  input.on("change", function () {
    const id = nameToId.get(this.value);
    if (id != null) loadPlayer(id);
  });

  const legend = root.append("div").attr("class", "timeline-legend");
  const status = root.append("p").attr("class", "section-note timeline-status");

  const width = 1100;
  const margin = { top: 24, right: 150, bottom: 26, left: 150 };
  const panelH = [100, 92, 110, 120];
  const panelGap = 26;
  const panelY = panelH.map((_, i) => d3.sum(panelH.slice(0, i)) + i * panelGap);
  const innerW = width - margin.left - margin.right;
  const innerH = panelY[panelY.length - 1] + panelH[panelH.length - 1];

  const svg = root.append("svg")
    .attr("viewBox", `0 0 ${width} ${innerH + margin.top + margin.bottom}`)
    .attr("role", "img");
  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  const x = d3.scaleTime().range([0, innerW]);
  const testBand = g.append("rect").attr("class", "test-band").attr("y", -4)
    .attr("height", innerH + 4).attr("fill", COLORS.testBand);
  const testLabel = g.append("text").attr("class", "tl-note").attr("y", -10);
  const updateLines = g.append("g").attr("class", "update-lines");

  const PANEL_TITLES = [
    ["Recent form", "minutes per appearance"],
    ["Recent-form effect", "on the + recent form prediction"],
    ["Recorded valuation", "market value"],
    ["Prediction residual", "observed − predicted, at interval end"],
  ];
  const panels = PANEL_TITLES.map((titleText, i) => {
    const pg = g.append("g").attr("transform", `translate(0,${panelY[i]})`);
    const lab = pg.append("text").attr("class", "tl-panel-title").attr("x", -margin.left + 4)
      .attr("y", panelH[i] / 2 - 8);
    lab.append("tspan").attr("x", -margin.left + 4).text(titleText[0]);
    lab.append("tspan").attr("x", -margin.left + 4).attr("dy", 16).attr("class", "tl-panel-sub").text(titleText[1]);
    return {
      g: pg,
      height: panelH[i],
      grid: pg.append("g").attr("class", "tl-grid"),
      yAxis: pg.append("g").attr("class", "tl-axis").attr("transform", `translate(${innerW},0)`),
      body: pg.append("g"),
      sub: lab.select(".tl-panel-sub"),
    };
  });

  const xAxis = g.append("g").attr("class", "tl-axis").attr("transform", `translate(0,${innerH})`);

  // Crosshair + tooltip
  const crosshair = g.append("line").attr("class", "crosshair").attr("y1", -4).attr("y2", innerH)
    .attr("stroke", "#0b0b0b").attr("stroke-width", 1).attr("opacity", 0);
  const overlay = g.append("rect").attr("width", innerW).attr("height", innerH)
    .attr("fill", "transparent");
  const tooltip = d3.select("#tooltip");

  // ---------- rendering ----------

  function rollingMeanMinutes(apps) {
    const out = [];
    for (let i = 0; i < apps.length; i += 1) {
      const window = apps.slice(Math.max(0, i - 4), i + 1);
      out.push({
        date: toDate(apps[i][0]),
        value: d3.mean(window, (a) => a[1]),
        complete: window.length === 5,
      });
    }
    return out;
  }

  function render() {
    const rec = state.record;
    const info = DATA.players.players[state.playerId] || {};
    const learnerLabel = meta.learnerLabels[state.learner];
    kicker.text(`Linked player timeline · ${learnerLabel}`);
    title.text(info.name || "Select a player");
    subtitle.text(
      [info.subPosition, info.league, info.value != null ? `latest value ${fmtEuro(info.value)}` : null]
        .filter(Boolean).join(" · ")
    );
    svg.attr("aria-label", `Timeline for ${info.name || "player"}: recent minutes, market value, and prediction residuals`);

    if (!rec) return;

    const apps = rec.a;
    const vals = rec.v;
    const preds = rec.p;
    const lastDay = d3.max([
      d3.max(apps, (a) => a[0]) ?? 0,
      d3.max(vals, (v) => v[0]) ?? 0,
      d3.max(preds, (p) => p[1]) ?? 0,
    ]);
    x.domain([ORIGIN, toDate(lastDay + 20)]);

    testBand.attr("x", x(TEST_START)).attr("width", Math.max(0, innerW - x(TEST_START)));
    testLabel.attr("x", x(TEST_START) + 4).text(`Test period (from ${fmtDate(TEST_START)})`);

    const spanYears = (x.domain()[1] - x.domain()[0]) / (365.25 * 86400000);
    xAxis.call(d3.axisBottom(x).ticks(d3.timeMonth.every(spanYears > 3 ? 6 : 3))
      .tickFormat(d3.timeFormat("%b %Y")).tickSizeOuter(0));

    // Valuation update guides across all panels
    updateLines.selectAll("line").data(vals.filter((v) => v[0] >= 0)).join("line")
      .attr("x1", (v) => x(toDate(v[0]))).attr("x2", (v) => x(toDate(v[0])))
      .attr("y1", -4).attr("y2", innerH)
      .attr("stroke", COLORS.grid).attr("stroke-dasharray", "3,3");

    // Panel 1: minutes
    const p1 = panels[0];
    const yMin = d3.scaleLinear().domain([0, Math.max(90, d3.max(apps, (a) => a[1]) || 90)]).range([p1.height, 0]);
    p1.yAxis.call(d3.axisRight(yMin).ticks(3).tickSize(0).tickPadding(6));
    p1.grid.selectAll("line").data(yMin.ticks(3)).join("line")
      .attr("x1", 0).attr("x2", innerW).attr("y1", yMin).attr("y2", yMin).attr("stroke", COLORS.grid);
    const barW = Math.max(1.5, Math.min(4, innerW / Math.max(apps.length, 1) * 0.6));
    p1.body.selectAll("rect.min").data(apps).join("rect").attr("class", "min")
      .attr("x", (a) => x(toDate(a[0])) - barW / 2).attr("width", barW)
      .attr("y", (a) => yMin(a[1])).attr("height", (a) => yMin(0) - yMin(a[1]))
      .attr("fill", COLORS.minutes);
    const form = rollingMeanMinutes(apps);
    // Break the line across gaps of more than 60 days without an appearance.
    const formPath = [];
    form.forEach((d, i) => {
      if (i > 0 && apps[i][0] - apps[i - 1][0] > 60) formPath.push({ gap: true });
      formPath.push(d);
    });
    p1.body.selectAll("path.form").data([formPath]).join("path").attr("class", "form")
      .attr("fill", "none").attr("stroke", COLORS.form).attr("stroke-width", 2)
      .attr("d", d3.line().defined((d) => !d.gap && d.complete).x((d) => x(d.date)).y((d) => yMin(d.value)));
    p1.body.selectAll("text.empty").data(apps.length ? [] : [1]).join("text").attr("class", "empty tl-note")
      .attr("x", innerW / 2).attr("y", p1.height / 2).attr("text-anchor", "middle")
      .text("No recorded appearances in this window");

    // Panel 2: recent-form contribution to the combined prediction, drawn at
    // the valuation date when the prediction is made.
    const pc = panels[1];
    const iContrib = contribIndex(state.learner);
    const contrib = iContrib == null ? [] : preds.map((p) => ({ date: toDate(p[0]), value: p[iContrib] }));
    pc.sub.text(`log points · ${CONTRIB_LABEL[state.learner] || ""}`);
    const cMax = Math.max(0.05, d3.max(contrib, (c) => Math.abs(c.value)) || 0.05);
    const yCon = d3.scaleLinear().domain([-cMax * 1.15, cMax * 1.15]).range([pc.height, 0]).nice();
    pc.yAxis.call(d3.axisRight(yCon).ticks(3).tickSize(0).tickPadding(6)
      .tickFormat((v) => (v === 0 ? "0" : fmtSigned(v, 2))));
    pc.grid.selectAll("line").data(yCon.ticks(3)).join("line")
      .attr("x1", 0).attr("x2", innerW).attr("y1", yCon).attr("y2", yCon)
      .attr("stroke", (v) => (v === 0 ? "#c3c2b7" : COLORS.grid));
    const conW = 7;
    pc.body.selectAll("rect.contrib").data(contrib).join("rect").attr("class", "contrib")
      .attr("x", (c) => x(c.date) - conW / 2).attr("width", conW)
      .attr("y", (c) => Math.min(yCon(c.value), yCon(0)))
      .attr("height", (c) => Math.max(1, Math.abs(yCon(c.value) - yCon(0))))
      .attr("rx", 2)
      .attr("fill", COLORS.combined);
    pc.body.selectAll("text.empty").data(contrib.length ? [] : [1]).join("text")
      .attr("class", "empty tl-note").attr("x", innerW / 2).attr("y", pc.height / 2)
      .attr("text-anchor", "middle").text("No test-period predictions for this player");

    // Panel 3: valuation step line
    const p2 = panels[2];
    const valPoints = vals.map((v) => ({ date: toDate(Math.max(v[0], 0)), raw: v[0], value: v[1] }));
    if (valPoints.length) valPoints.push({ date: x.domain()[1], raw: null, value: valPoints[valPoints.length - 1].value });
    const yVal = d3.scaleLinear().domain([0, (d3.max(vals, (v) => v[1]) || 1) * 1.1]).range([p2.height, 0]).nice();
    p2.yAxis.call(d3.axisRight(yVal).ticks(3).tickSize(0).tickPadding(6).tickFormat(fmtEuro));
    p2.grid.selectAll("line").data(yVal.ticks(3)).join("line")
      .attr("x1", 0).attr("x2", innerW).attr("y1", yVal).attr("y2", yVal).attr("stroke", COLORS.grid);
    p2.body.selectAll("path.value").data([valPoints]).join("path").attr("class", "value")
      .attr("fill", "none").attr("stroke", COLORS.value).attr("stroke-width", 2)
      .attr("d", d3.line().curve(d3.curveStepAfter).x((d) => x(d.date)).y((d) => yVal(d.value)));
    p2.body.selectAll("circle.update").data(vals.filter((v) => v[0] >= 0)).join("circle").attr("class", "update")
      .attr("cx", (v) => x(toDate(v[0]))).attr("cy", (v) => yVal(v[1])).attr("r", 4.5)
      .attr("fill", "#fcfcfb").attr("stroke", COLORS.value).attr("stroke-width", 2);

    // Panel 4: residuals for the selected learner
    const p3 = panels[3];
    const iLong = modelIndex(`${state.learner}_long`);
    const iComb = modelIndex(`${state.learner}_combined`);
    const series = [
      { key: "long", label: "Long-term", color: COLORS.long,
        points: preds.map((p) => ({ date: toDate(p[1]), residual: p[2] - p[iLong], row: p })) },
      { key: "combined", label: "+ recent form", color: COLORS.combined,
        points: preds.map((p) => ({ date: toDate(p[1]), residual: p[2] - p[iComb], row: p })) },
    ];
    const rMax = Math.max(0.1, d3.max(series, (s) => d3.max(s.points, (p) => Math.abs(p.residual))) || 0.1);
    const yRes = d3.scaleLinear().domain([-rMax * 1.1, rMax * 1.1]).range([p3.height, 0]).nice();
    p3.yAxis.call(d3.axisRight(yRes).ticks(4).tickSize(0).tickPadding(6).tickFormat((v) => (v === 0 ? "0" : fmtSigned(v, 2))));
    p3.grid.selectAll("line").data(yRes.ticks(4)).join("line")
      .attr("x1", 0).attr("x2", innerW).attr("y1", yRes).attr("y2", yRes)
      .attr("stroke", (v) => (v === 0 ? "#c3c2b7" : COLORS.grid));
    const seriesG = p3.body.selectAll("g.series").data(series, (s) => s.key).join("g").attr("class", "series");
    seriesG.selectAll("path").data((s) => [s]).join("path")
      .attr("fill", "none").attr("stroke", (s) => s.color).attr("stroke-width", 2)
      .attr("d", (s) => d3.line().x((p) => x(p.date)).y((p) => yRes(p.residual))(s.points));
    seriesG.selectAll("circle").data((s) => s.points.map((p) => ({ ...p, color: s.color }))).join("circle")
      .attr("cx", (p) => x(p.date)).attr("cy", (p) => yRes(p.residual)).attr("r", 4.5)
      .attr("fill", (p) => p.color).attr("stroke", "#fcfcfb").attr("stroke-width", 2);
    // Direct labels at the last point of each series
    const lastLabels = series.filter((s) => s.points.length).map((s) => {
      const last = s.points[s.points.length - 1];
      return { label: s.label, color: s.color, x: innerW + 52, y: yRes(last.residual) };
    });
    if (lastLabels.length === 2 && Math.abs(lastLabels[0].y - lastLabels[1].y) < 14) {
      const mid = (lastLabels[0].y + lastLabels[1].y) / 2;
      const [a, b] = lastLabels[0].y <= lastLabels[1].y ? [0, 1] : [1, 0];
      lastLabels[a].y = mid - 7;
      lastLabels[b].y = mid + 7;
    }
    const direct = p3.body.selectAll("g.direct").data(lastLabels).join((enter) => {
      const e = enter.append("g").attr("class", "direct");
      e.append("line").attr("stroke-width", 2);
      e.append("text").attr("class", "tl-note").attr("dominant-baseline", "middle").style("fill", "#0b0b0b");
      return e;
    });
    direct.select("line").attr("x1", (d) => d.x - 4).attr("x2", (d) => d.x + 8)
      .attr("y1", (d) => d.y).attr("y2", (d) => d.y).attr("stroke", (d) => d.color);
    direct.select("text").attr("x", (d) => d.x + 12).attr("y", (d) => d.y).text((d) => d.label);

    // Legend
    legend.selectAll("*").remove();
    const items = [
      { swatch: "bar", color: COLORS.minutes, text: "Minutes in a match" },
      { swatch: "line", color: COLORS.form, text: "Mean of last 5 appearances" },
      { swatch: "bar", color: COLORS.combined, text: "Recent-form effect on the prediction" },
      { swatch: "dot", color: COLORS.value, text: "Valuation update" },
      { swatch: "line", color: COLORS.long, text: `${meta.learnerLabels[state.learner]} long-term residual` },
      { swatch: "line", color: COLORS.combined, text: `${meta.learnerLabels[state.learner]} + recent form residual` },
    ];
    const li = legend.selectAll("span.item").data(items).join("span").attr("class", "item");
    li.append("span").attr("class", (d) => `swatch ${d.swatch}`).style("--c", (d) => d.color);
    li.append("span").text((d) => d.text);

    const testRows = preds.length;
    const meanAbs = (idx) => d3.mean(preds, (p) => Math.abs(p[2] - p[idx]));
    status.text(
      testRows
        ? `${testRows} test-period valuation updates · mean |residual| long-term ${meanAbs(iLong).toFixed(3)}, ` +
          `with recent form ${meanAbs(iComb).toFixed(3)}. Residuals appear when the next valuation is published. ` +
          `Temporal alignment does not imply causation.`
        : "No test-period valuation updates for this player."
    );

    // Crosshair snapping targets
    const targets = [
      ...apps.map((a) => a[0]),
      ...vals.filter((v) => v[0] >= 0).map((v) => v[0]),
      ...preds.map((p) => p[1]),
    ].sort(d3.ascending);
    const bisect = d3.bisector((d) => d).center;

    overlay
      .on("pointermove", (event) => {
        if (!targets.length) return;
        const [mx] = d3.pointer(event);
        const day = d3.timeDay.count(ORIGIN, d3.timeDay.round(x.invert(mx)));
        const snapped = targets[bisect(targets, day)];
        const sx = x(toDate(snapped));
        crosshair.attr("x1", sx).attr("x2", sx).attr("opacity", 0.35);
        showTooltip(event, snapped, { apps, vals, preds, iLong, iComb, iContrib, form });
      })
      .on("pointerleave", () => {
        crosshair.attr("opacity", 0);
        tooltip.attr("hidden", true);
      });
  }

  function showTooltip(event, day, ctx) {
    tooltip.attr("hidden", null).selectAll("*").remove();
    tooltip.append("div").attr("class", "tt-title").text(fmtDate(toDate(day)));
    const add = (k, v) => {
      const row = tooltip.append("div").attr("class", "tt-row");
      row.append("span").text(k);
      row.append("b").text(v);
    };
    const appIdx = d3.bisector((a) => a[0]).right(ctx.apps, day) - 1;
    const match = ctx.apps.find((a) => a[0] === day);
    if (match) add("Match", `${match[1]}′ · ${match[2]} G · ${match[3]} A`);
    if (appIdx >= 0 && ctx.form[appIdx]) add("Mean min, last 5", ctx.form[appIdx].value.toFixed(0));
    const valIdx = d3.bisector((v) => v[0]).right(ctx.vals, day) - 1;
    if (valIdx >= 0) {
      const isUpdate = ctx.vals[valIdx][0] === day;
      add(isUpdate ? "Valuation update" : "Market value", fmtEuro(ctx.vals[valIdx][1]));
    }
    // A valuation date can close one interval and open the next, so the
    // residual (interval ending here) and the new forecast (interval starting
    // here) are listed under separate headings with their own date ranges.
    const section = (text) => tooltip.append("div").attr("class", "tt-section").text(text);
    const shortDate = (d) => fmtShort(toDate(d));
    const closed = ctx.preds.find((p) => p[1] === day);
    if (closed) {
      section(`Interval ${shortDate(closed[0])} → ${shortDate(closed[1])} (evaluated)`);
      add("Predicted Δ, long-term", fmtSigned(closed[ctx.iLong]));
      add("Predicted Δ, + recent form", fmtSigned(closed[ctx.iComb]));
      add("Observed Δ log value", fmtSigned(closed[2]));
      add("Residual, long-term", fmtSigned(closed[2] - closed[ctx.iLong]));
      add("Residual, + recent form", fmtSigned(closed[2] - closed[ctx.iComb]));
    }
    const made = ctx.preds.find((p) => p[0] === day);
    if (made) {
      section(`Interval ${shortDate(made[0])} → ${shortDate(made[1])} (forecast made today)`);
      add("Predicted Δ, long-term", fmtSigned(made[ctx.iLong]));
      add("Predicted Δ, + recent form", fmtSigned(made[ctx.iComb]));
      if (ctx.iContrib != null) add("of which recent-form effect", fmtSigned(made[ctx.iContrib]));
    }
    const node = tooltip.node();
    const rect = node.getBoundingClientRect();
    let left = event.clientX + 14;
    let top = event.clientY + 14;
    if (left + rect.width > window.innerWidth - 8) left = event.clientX - rect.width - 14;
    if (top + rect.height > window.innerHeight - 8) top = event.clientY - rect.height - 14;
    tooltip.style("left", `${left}px`).style("top", `${top}px`);
  }

  async function loadPlayer(playerId) {
    state.playerId = playerId;
    status.text("Loading…");
    try {
      const shard = await loadShard(playerId % tmeta.shards);
      if (state.playerId !== playerId) return; // a newer selection won
      state.record = shard[String(playerId)] || { a: [], v: [], p: [] };
      render();
    } catch (error) {
      status.text(`${error.message}. Open the page through a local web server if it was opened from disk.`);
    }
  }

  // Optional initial player from the URL, e.g. ?player=937958
  const urlPlayer = Number(new URLSearchParams(window.location.search).get("player"));
  const initialPlayer = DATA.players.players[urlPlayer] ? urlPlayer : null;

  document.addEventListener("playerselect", (event) => {
    if (event.detail.learner) state.learner = event.detail.learner;
    const useUrl = event.detail.initial && initialPlayer != null;
    loadPlayer(useUrl ? initialPlayer : event.detail.playerId);
    if (!event.detail.initial) {
      document.getElementById("timeline-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });
  document.addEventListener("learnerchange", (event) => {
    state.learner = event.detail.learner;
    if (state.record) render();
  });
})();
