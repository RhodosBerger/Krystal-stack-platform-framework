/* ============================================================================
 * KRYSTAL STACK // UNIFIED TELEMETRY TRACKER & DESIGN MANUAL v2.0 SWITCHER
 * ----------------------------------------------------------------------------
 * Passive telemetry observer & cross-UI navigation bar (Render(S) != S).
 * Tracks page views, button actions, battle animations, Witcher contracts,
 * FPS heartbeats, and UMA compliance across all connected 127.0.0.1:8080 UIs.
 * ============================================================================ */
(function () {
  if (window.__krystalTrackerMounted) return;
  window.__krystalTrackerMounted = true;

  const TRACK_ENDPOINT = "/api/showcase/telemetry_track";
  const path = window.location.pathname || "/";
  const surface =
    path === "/" || path === "/index.html"
      ? "mission_control_hub"
      : path.replace(/^\/(api\/showcase|static)\//, "").replace(/\.html$/, "") || "hub_page";

  const localLog = [];
  let totalSent = 0;
  let totalServerEvents = 0;
  let lastFps = 60;
  let rafFrames = 0;
  let rafLast = performance.now();

  function measureFpsLoop(now) {
    rafFrames += 1;
    if (now - rafLast >= 1000) {
      lastFps = Math.max(1, Math.round((rafFrames * 1000) / (now - rafLast)));
      rafFrames = 0;
      rafLast = now;
      const badgeFps = document.getElementById("krTrackFps");
      if (badgeFps) badgeFps.textContent = `${lastFps} FPS`;
    }
    requestAnimationFrame(measureFpsLoop);
  }
  requestAnimationFrame(measureFpsLoop);

  function postTelemetry(eventType, detail, umaVal, hpVal) {
    const payload = {
      surface,
      path,
      event_type: String(eventType || "ui_action"),
      detail: detail && typeof detail === "object" ? detail : { label: String(detail || "") },
      fps: lastFps,
      uma_utilization: typeof umaVal === "number" ? umaVal : 0.34,
      vital_hp: typeof hpVal === "number" ? Math.min(6, Math.max(0, Math.round(hpVal))) : 6,
      ts_iso: new Date().toISOString(),
    };
    localLog.unshift(payload);
    if (localLog.length > 25) localLog.pop();
    totalSent += 1;
    updateCounterPill();

    try {
      fetch(TRACK_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        keepalive: true,
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((res) => {
          if (res && typeof res.total_tracked === "number") {
            totalServerEvents = res.total_tracked;
            updateCounterPill();
            if (Array.isArray(res.recent_events)) renderDrawerRows(res.recent_events);
          }
        })
        .catch(() => {});
    } catch (_err) {}
  }

  function updateCounterPill() {
    const cnt = document.getElementById("krTrackCount");
    if (cnt) cnt.textContent = `${totalServerEvents || totalSent}`;
    const hubPill = document.getElementById("trackedEventsCount");
    if (hubPill) hubPill.textContent = `${totalServerEvents || totalSent}`;
  }

  function renderDrawerRows(events) {
    const list = document.getElementById("krTrackList");
    if (!list) return;
    list.innerHTML = (events || localLog)
      .slice(0, 10)
      .map(
        (ev) =>
          `<div class="kr-trk-row"><span class="kr-trk-surf">${ev.surface}</span><span class="kr-trk-ev">${ev.event_type}</span><span class="kr-trk-fps">${Math.round(ev.fps || 60)} FPS</span></div>`
      )
      .join("");
  }

  function mountUnifiedDock() {
    const style = document.createElement("style");
    style.textContent = `
      #kr-telemetry-dock { position: fixed; bottom: 10px; right: 12px; z-index: 9998; font-family: 'Fira Code', ui-monospace, monospace; font-size: 11px; color: #f1f5f9; }
      .kr-dock-bar { display: flex; align-items: center; gap: 6px; padding: 5px 9px; border-radius: 9px; background: rgba(9, 13, 24, 0.94); border: 1px solid rgba(255, 255, 255, 0.14); border-top: 2px solid #ed1c24; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.65); backdrop-filter: blur(12px); }
      .kr-dock-btn { cursor: pointer; padding: 3px 8px; border-radius: 6px; border: 1px solid rgba(56, 189, 248, 0.35); background: rgba(15, 23, 42, 0.9); color: #e2e8f0; font-size: 10.5px; font-weight: 600; text-decoration: none; }
      .kr-dock-btn:hover { border-color: #fbbf24; color: #fbbf24; }
      .kr-dock-panel { display: none; position: absolute; bottom: calc(100% + 6px); right: 0; width: 320px; max-height: 310px; overflow-y: auto; padding: 10px; border-radius: 10px; background: rgba(9, 13, 24, 0.98); border: 1px solid rgba(56, 189, 248, 0.4); box-shadow: 0 14px 34px rgba(0, 0, 0, 0.8); }
      .kr-dock-panel.open { display: block; }
      .kr-dock-panel a { display: block; padding: 5px 7px; border-radius: 6px; color: #e2e8f0; text-decoration: none; font-size: 11px; }
      .kr-dock-panel a:hover { background: rgba(56, 189, 248, 0.14); color: #38bdf8; }
      .kr-dock-title { font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; border-bottom: 1px solid rgba(255,255,255,0.09); padding-bottom: 4px; margin: 6px 0; }
      .kr-trk-row { display: grid; grid-template-columns: 1fr auto auto; gap: 6px; padding: 3px 0; border-bottom: 1px dashed rgba(255,255,255,0.06); font-size: 10px; }
      .kr-trk-surf { color: #38bdf8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .kr-trk-ev { color: #fbbf24; }
      .kr-trk-fps { color: #10b981; }
    `;
    document.head.appendChild(style);

    const wrap = document.createElement("div");
    wrap.id = "kr-telemetry-dock";
    wrap.innerHTML = `
      <div class="kr-dock-panel" id="krNavPanel">
        <div class="kr-dock-title">Režimy Toho Istého Jadra (Render_k(S) != S)</div>
        <div id="krModesList">
          <a href="/api/showcase/krystal_engine_v2">⚔️ Režim 1: Witcher 3 × Tatry 3D Súboj</a>
          <a href="/api/showcase/lost_heaven_hybrid">🌆 Režim 2: Lost Heaven Noir Konvoj</a>
          <a href="/api/showcase/best_practices_game">🏛️ Režim 3: Kódex &amp; Hex Stratégia</a>
          <a href="/ui-kit">💎 Režim 4: Design System v2.0 (State B)</a>
        </div>
        <div class="kr-dock-title">Všetky Rozhrania (Design System v2.0)</div>
        <a href="/">🏠 Mission Control Hub (:8080)</a>
        <a href="/api/showcase/webgl2_arena">🏟️ WebGL2 Taktická Aréna</a>
        <a href="/lab">⚡ AI Performance Lab &amp; Benchmark</a>
        <a href="/manual">📖 Design Manuál</a>
        <div class="kr-dock-title">Živá Telemetria Naprieč UI (HP ≤ 6 · UMA &lt; 0.78)</div>
        <div id="krTrackList"></div>
      </div>
      <div class="kr-dock-bar">
        <span style="color:#10b981;">●</span>
        <span id="krTrackFps" style="color:#38bdf8;">60 FPS</span>
        <button type="button" class="kr-dock-btn" id="krBtnTrack">📡 Track: <strong id="krTrackCount">0</strong> ▾</button>
        ${surface !== "mission_control_hub" ? '<a class="kr-dock-btn" href="/">🏠 Hub</a>' : ""}
      </div>
    `;
    document.body.appendChild(wrap);

    const btn = document.getElementById("krBtnTrack");
    const panel = document.getElementById("krNavPanel");
    if (btn && panel) {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        panel.classList.toggle("open");
        if (panel.classList.contains("open")) {
          fetch(TRACK_ENDPOINT)
            .then((r) => (r.ok ? r.json() : null))
            .then((res) => {
              if (res && Array.isArray(res.recent_events)) renderDrawerRows(res.recent_events);
              else renderDrawerRows(localLog);
            })
            .catch(() => renderDrawerRows(localLog));
        }
      });
      document.addEventListener("click", () => panel.classList.remove("open"));
      panel.addEventListener("click", (e) => e.stopPropagation());
    }
  }

  document.addEventListener("click", (ev) => {
    const target = ev.target && ev.target.closest ? ev.target.closest("button, a") : null;
    if (!target || target.id === "krBtnTrack") return;
    const label = (target.id || target.textContent || "action").trim().slice(0, 48);
    postTelemetry("ui_click", { id: target.id || null, label });
  });

  window.KrystalTracker = {
    track: (eventType, detail, umaVal, hpVal) => postTelemetry(eventType, detail, umaVal, hpVal),
    surface,
    getLocalEvents: () => localLog.slice(),
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      mountUnifiedDock();
      postTelemetry("page_view", { title: document.title });
    });
  } else {
    mountUnifiedDock();
    postTelemetry("page_view", { title: document.title });
  }
})();
