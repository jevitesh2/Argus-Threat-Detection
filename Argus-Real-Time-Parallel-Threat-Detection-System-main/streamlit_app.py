"""
app.py  —  Streamlit Demo for Parallel Threat Detection
══════════════════════════════════════════════════════════════════
Run:
    streamlit run app.py

Features
────────
  • Webcam live-feed (via st.camera_input) + optional video-file upload
  • Real-time threat scores, level badge, and score bars
  • Live annotated frame rendered frame-by-frame
  • Alert log table (auto-updated)
  • Sidebar controls: model path, confidence, pause MediaPipe, reset log
══════════════════════════════════════════════════════════════════
"""

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from threat_core import ThreatEngine, ThreatLevel, LEVEL_HEX

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Threat Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* Dark theme base */
body, .stApp { background-color: #0d0f14; color: #e2e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #13161f;
    border-right: 1px solid #1e2436;
}

/* Threat badge */
.threat-badge {
    display: inline-block;
    padding: 6px 20px;
    border-radius: 6px;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    font-family: 'Courier New', monospace;
}
.badge-LOW    { background:#14532d; color:#22c55e; border:1px solid #22c55e; }
.badge-MEDIUM { background:#431407; color:#f97316; border:1px solid #f97316; }
.badge-HIGH   { background:#450a0a; color:#ef4444; border:1px solid #ef4444;
                animation: pulse 0.6s infinite alternate; }
@keyframes pulse { from { opacity:1; } to { opacity:0.55; } }

/* Score bar track */
.score-track {
    background: #1e2436;
    border-radius: 4px;
    height: 10px;
    width: 100%;
    overflow: hidden;
    margin: 2px 0 6px 0;
}
.score-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.2s ease;
}

/* Metric tile */
.metric-tile {
    background: #13161f;
    border: 1px solid #1e2436;
    border-radius: 8px;
    padding: 10px 14px;
    text-align: center;
}
.metric-value { font-size: 1.6rem; font-weight: 700; font-family: monospace; }
.metric-label { font-size: 0.72rem; color: #94a3b8; margin-top: 2px; }

/* Alert table */
.alert-row-HIGH   { color: #ef4444; }
.alert-row-MEDIUM { color: #f97316; }
.alert-row-LOW    { color: #22c55e; }

/* Section headers */
.section-head {
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    color: #64748b;
    text-transform: uppercase;
    margin-bottom: 6px;
    border-bottom: 1px solid #1e2436;
    padding-bottom: 4px;
}

/* Override Streamlit top padding */
.block-container { padding-top: 1rem !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "engine":               None,
        "engine_conf":          0.35,
        "engine_model":         "yolov8_updated.pt",
        "mp_paused":            False,
        "alert_log":            [],
        "last_fusion":          None,
        "last_annotated_frame": None,
        "last_fps":             0.0,
        "frame_count":          0,
        "use_webcam":           True,
        "last_video_id":        None,
        "video_playing":        False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ══════════════════════════════════════════════════════════════════
# ENGINE HELPERS
# ══════════════════════════════════════════════════════════════════

def get_engine() -> ThreatEngine:
    """Return the singleton engine, (re-)creating if needed."""
    s = st.session_state
    needs_new = (
        s["engine"] is None
        or s["engine"].conf != s["engine_conf"]
    )
    if needs_new:
        if s["engine"] is not None:
            s["engine"].stop()
        eng = ThreatEngine(
            model_path=s["engine_model"],
            conf=s["engine_conf"],
            device="cpu",
        )
        eng.start()
        s["engine"] = eng
    return s["engine"]


def decode_frame(img_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes → BGR numpy array."""
    arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    # Model path
    model_path = st.text_input(
        "YOLOv8 model path",
        value=st.session_state["engine_model"],
        help="Absolute or relative path to your .pt file. "
             "If the file doesn't exist the system runs in demo mode (no weapon detection).",
    )
    if model_path != st.session_state["engine_model"]:
        st.session_state["engine_model"] = model_path
        st.session_state["engine"] = None   # force reinit

    # Confidence
    conf = st.slider(
        "Detection confidence",
        min_value=0.10, max_value=0.95, step=0.05,
        value=st.session_state["engine_conf"],
    )
    if conf != st.session_state["engine_conf"]:
        st.session_state["engine_conf"] = conf
        if st.session_state["engine"]:
            st.session_state["engine"].set_conf(conf)

    st.divider()
    st.markdown("## 🎥 Input Source")
    use_webcam = st.toggle("Use live webcam", value=st.session_state["use_webcam"])
    st.session_state["use_webcam"] = use_webcam

    uploaded_video = None
    frame_stride = 2
    max_fps = 8
    if not use_webcam:
        uploaded_video = st.file_uploader(
            "Upload video file",
            type=["mp4", "avi", "mov", "mkv"],
            help="Upload a video to run threat detection on.",
        )
        frame_stride = st.slider(
            "Process every Nth frame",
            min_value=1, max_value=10, value=2,
            help="Higher values skip more frames for faster processing.",
        )
        max_fps = st.slider(
            "Playback speed limit (FPS)",
            min_value=1, max_value=30, value=8,
            help="Caps display frame rate so uploaded video plays smoothly.",
        )

    st.divider()
    st.markdown("## 🧠 MediaPipe Controls")
    mp_pause_btn = st.button(
        "⏸  Pause MediaPipe" if not st.session_state["mp_paused"]
        else "▶  Resume MediaPipe",
        width="stretch",
    )
    if mp_pause_btn:
        eng = st.session_state.get("engine")
        if eng:
            if st.session_state["mp_paused"]:
                eng.resume_mp()
                st.session_state["mp_paused"] = False
            else:
                eng.pause_mp()
                st.session_state["mp_paused"] = True

    st.divider()
    st.markdown("## 📋 Alert Log")
    if st.button("🗑  Clear log", width="stretch"):
        st.session_state["alert_log"] = []
        if st.session_state["engine"]:
            st.session_state["engine"]._log_buf.clear()
    if st.button("🖼  Clear saved screenshots", width="stretch"):
        shot_dir = Path("logs/screenshots")
        if shot_dir.exists():
            for p in shot_dir.glob("*.jpg"):
                p.unlink(missing_ok=True)
        st.session_state["alert_log"] = []
        if st.session_state["engine"]:
            st.session_state["engine"]._log_buf.clear()

    st.markdown("## ℹ️ Fusion weights")
    st.markdown("""
| Module | Weight |
|--------|--------|
| Weapon | 0.45 |
| Face / mask | 0.20 |
| Pose / behaviour | 0.15 |
| Hand–weapon grip | 0.20 |

Bonuses: +0.15 masked+weapon, +0.20 active grip
""")

# ══════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════

st.markdown("# 🔍 Parallel Threat Detection System")
st.markdown(
    '<p style="color:#64748b;font-size:0.85rem;">Real-time weapon + behaviour analysis · '
    'YOLOv8 · MediaPipe Face / Pose / Hands · Parallel threads</p>',
    unsafe_allow_html=True,
)

col_feed, col_dash = st.columns([3, 2], gap="large")

# ── Left: video feed + camera input ────────────────────────────
with col_feed:
    st.markdown('<div class="section-head">Live Feed</div>', unsafe_allow_html=True)

    if use_webcam:
        # st.camera_input gives one snapshot per click/auto-refresh
        cam_image = st.camera_input(
            label="Webcam",
            label_visibility="collapsed",
        )
        frame_source = cam_image
    else:
        frame_source = None

    annotated_placeholder = st.empty()
    fps_placeholder       = st.empty()
    video_controls_ph     = st.empty()
    progress_ph           = st.empty()
    video_status_ph       = st.empty()

# ── Right: dashboard ────────────────────────────────────────────
with col_dash:
    st.markdown('<div class="section-head">Threat Dashboard</div>', unsafe_allow_html=True)

    badge_ph      = st.empty()
    score_ph      = st.empty()
    breakdown_ph  = st.empty()
    grip_ph       = st.empty()
    behaviour_ph  = st.empty()

    st.divider()
    st.markdown('<div class="section-head">Alert Log (this session)</div>',
                unsafe_allow_html=True)
    log_ph = st.empty()

st.divider()
st.markdown('<div class="section-head">Captured Threat Screenshots</div>',
            unsafe_allow_html=True)
screenshots_ph = st.empty()

# ══════════════════════════════════════════════════════════════════
# HELPERS FOR RENDERING DASHBOARD
# ══════════════════════════════════════════════════════════════════

def _score_bar(label: str, value: float, color: str) -> str:
    pct = int(value * 100)
    return f"""
    <div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;
                  font-size:0.78rem;margin-bottom:2px;">
        <span>{label}</span>
        <span style="color:{color};font-weight:600;">{pct}%</span>
      </div>
      <div class="score-track">
        <div class="score-fill"
             style="width:{pct}%;background:{color};"></div>
      </div>
    </div>"""


def render_dashboard(fusion, fps: float):
    level   = fusion.threat_level.value
    hx      = fusion.hex_color()
    cls_map = {"LOW": "badge-LOW", "MEDIUM": "badge-MEDIUM", "HIGH": "badge-HIGH"}

    # Badge
    badge_ph.markdown(
        f'<span class="threat-badge {cls_map[level]}">{level}</span>'
        f'<span style="font-size:0.82rem;color:#64748b;margin-left:12px;">'
        f'score {fusion.threat_score:.0%}</span>',
        unsafe_allow_html=True,
    )

    # Overall score bar
    score_ph.markdown(
        _score_bar("Overall threat score", fusion.threat_score, hx),
        unsafe_allow_html=True,
    )

    # Sub-score breakdown
    breakdown_html = (
        _score_bar("🔫 Weapon",       fusion.weapon_score,      "#ef4444")
        + _score_bar("😷 Face / mask", fusion.face_score,        "#f97316")
        + _score_bar("🏃 Behaviour",   fusion.behavior_score,    "#eab308")
        + _score_bar("✋ Grip / interact", fusion.interaction_score, "#a855f7")
    )
    breakdown_ph.markdown(breakdown_html, unsafe_allow_html=True)

    # Grip alert
    if fusion.active_grip:
        grip_ph.error("✋ WEAPON GRIP CONFIRMED — IMMEDIATE THREAT")
    else:
        grip_ph.empty()

    # Behaviour + weapons
    lines = []
    if fusion.weapons_found:
        seen = list(dict.fromkeys(fusion.weapons_found))
        lines.append(f"**Weapons detected:** {', '.join(seen)}")
    if fusion.masked_faces:
        lines.append(f"**Masked faces:** {fusion.masked_faces}")
    if fusion.top_behavior != "normal":
        lines.append(f"**Behaviour:** {fusion.top_behavior.replace('_',' ').title()}")
    if lines:
        behaviour_ph.warning("  \n".join(lines))
    else:
        behaviour_ph.empty()


def render_log(log: list):
    if not log:
        log_ph.caption("No alerts yet.")
        return
    rows = []
    for ev in reversed(log[-20:]):    # newest first, last 20
        lvl   = ev.get("threat_level", "")
        color = LEVEL_HEX.get(ThreatLevel(lvl) if lvl in ThreatLevel._value2member_map_ else ThreatLevel.LOW, "#94a3b8")
        rows.append(
            f'<tr style="color:{color};">'
            f'<td>{ev.get("timestamp","")}</td>'
            f'<td><b>{lvl}</b></td>'
            f'<td>{ev.get("threat_score",0):.0%}</td>'
            f'<td>{", ".join(ev.get("weapons_found",[]) or ["-"])}</td>'
            f'<td>{"Yes" if ev.get("active_grip") else "No"}</td>'
            f'</tr>'
        )
    table_html = """
    <table style="width:100%;font-size:0.75rem;border-collapse:collapse;">
      <thead>
        <tr style="color:#64748b;border-bottom:1px solid #1e2436;">
          <th align="left">Time</th><th align="left">Level</th>
          <th align="left">Score</th><th align="left">Weapons</th>
          <th align="left">Grip</th>
        </tr>
      </thead>
      <tbody>
    """ + "\n".join(rows) + "</tbody></table>"
    log_ph.markdown(table_html, unsafe_allow_html=True)


def _load_event_metadata(log: list) -> dict:
    """Map resolved screenshot path -> event dict from events.jsonl + session log."""
    meta = {}
    events_file = Path("logs/events/events.jsonl")
    if events_file.exists():
        import json
        for line in events_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
                shot = ev.get("screenshot")
                if shot:
                    meta[str(Path(shot).resolve())] = ev
            except Exception:
                continue
    for ev in log:
        shot = ev.get("screenshot")
        if shot:
            meta[str(Path(shot).resolve())] = ev
    return meta


def render_screenshots(log: list, max_items: int = 12):
    """Render captured MEDIUM/HIGH threat screenshots in a responsive grid."""
    shot_dir = Path("logs/screenshots")
    files = []
    seen = set()

    if shot_dir.exists():
        for p in sorted(shot_dir.glob("*.jpg"), key=lambda x: x.stat().st_mtime, reverse=True):
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                files.append(p)

    for ev in reversed(log):
        shot = ev.get("screenshot")
        if shot:
            p = Path(shot)
            if p.exists():
                rp = str(p.resolve())
                if rp not in seen:
                    seen.add(rp)
                    files.append(p)

    if not files:
        screenshots_ph.caption(
            "No threat screenshots captured yet (automatically saved on MEDIUM / HIGH threats)."
        )
        return

    meta = _load_event_metadata(log)
    shown = files[:max_items]
    with screenshots_ph.container():
        cols = st.columns(3)
        for idx, p in enumerate(shown):
            ev = meta.get(str(p.resolve()))
            if ev:
                weapons = ", ".join(dict.fromkeys(ev.get("weapons_found") or [])) or "none"
                caption = (
                    f"{ev.get('threat_level', 'ALERT')} · "
                    f"{ev.get('threat_score', 0):.0%} · "
                    f"{weapons} · {ev.get('timestamp', '')}"
                )
            else:
                caption = p.name
            with cols[idx % 3]:
                st.image(p.read_bytes(), caption=caption, width="stretch")

# ══════════════════════════════════════════════════════════════════
# PROCESS LOOP  (runs once per Streamlit script re-run)
# ══════════════════════════════════════════════════════════════════

engine = get_engine()

# Always render existing screenshots up front so they're visible immediately
render_screenshots(st.session_state["alert_log"])

# ── Webcam path ─────────────────────────────────────────────────
if use_webcam and frame_source is not None:
    raw_bytes = frame_source.getvalue()
    frame     = decode_frame(raw_bytes)

    if frame is not None:
        result = engine.process_frame(frame)
        fusion = result.fusion

        st.session_state["last_annotated_frame"] = result.annotated_frame
        st.session_state["last_fusion"] = fusion
        st.session_state["last_fps"] = result.fps

        annotated_placeholder.image(
            bgr_to_rgb(result.annotated_frame),
            caption=f"Frame {st.session_state['frame_count']} · {result.timestamp}",
            width="stretch",
            output_format="JPEG",
        )
        fps_placeholder.caption(f"FPS (moving avg): {result.fps:.1f}")

        render_dashboard(fusion, result.fps)

        if result.log_entries:
            st.session_state["alert_log"].extend(result.log_entries)
            render_screenshots(st.session_state["alert_log"])

        render_log(st.session_state["alert_log"])
        st.session_state["frame_count"] += 1

# ── Uploaded video path ─────────────────────────────────────────
elif not use_webcam and uploaded_video is not None:
    video_bytes = uploaded_video.getvalue()
    suffix = Path(uploaded_video.name).suffix or ".mp4"
    tmp = Path(f"logs/_tmp_video{suffix}")
    video_id = f"{uploaded_video.name}:{len(video_bytes)}"

    if st.session_state["last_video_id"] != video_id or not tmp.exists():
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(video_bytes)
        st.session_state["last_video_id"] = video_id
        st.session_state["video_playing"] = True
        st.session_state["last_annotated_frame"] = None

    with video_controls_ph.container():
        if st.session_state["video_playing"]:
            if st.button("⏹ Stop video processing", key="stop_video_btn", width="stretch"):
                st.session_state["video_playing"] = False
                st.rerun()
        else:
            if st.button("▶ Play / Replay video", key="play_video_btn", width="stretch"):
                st.session_state["video_playing"] = True
                st.rerun()

    if st.session_state["video_playing"]:
        cap = cv2.VideoCapture(str(tmp))
        if not cap.isOpened():
            st.session_state["video_playing"] = False
            video_status_ph.error(f"Could not open video file: {uploaded_video.name}")
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            video_status_ph.info(
                f"Video: {uploaded_video.name} · {total_frames} frames ({native_fps:.1f} source FPS) · "
                f"Processing every {frame_stride} frame(s), capped at {max_fps} FPS."
            )

            target_dt = 1.0 / max_fps
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                if frame_idx % frame_stride != 0:
                    continue

                t_start = time.time()
                result = engine.process_frame(frame)
                fusion = result.fusion

                st.session_state["last_annotated_frame"] = result.annotated_frame
                st.session_state["last_fusion"] = fusion
                st.session_state["last_fps"] = result.fps

                annotated_placeholder.image(
                    bgr_to_rgb(result.annotated_frame),
                    caption=f"Frame {frame_idx}/{total_frames}",
                    width="stretch",
                    output_format="JPEG",
                )
                fps_placeholder.caption(f"Processing FPS: {result.fps:.1f}")

                render_dashboard(fusion, result.fps)

                if result.log_entries:
                    st.session_state["alert_log"].extend(result.log_entries)
                    render_screenshots(st.session_state["alert_log"])
                render_log(st.session_state["alert_log"])

                if total_frames > 0:
                    progress_ph.progress(min(frame_idx / total_frames, 1.0))

                elapsed = time.time() - t_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

            cap.release()
            st.session_state["video_playing"] = False
            progress_ph.progress(1.0)
            video_status_ph.success("Video processing complete.")
            render_screenshots(st.session_state["alert_log"])
            with video_controls_ph.container():
                if st.button("▶ Replay video", key="replay_after_done", width="stretch"):
                    st.session_state["video_playing"] = True
                    st.rerun()
    else:
        if st.session_state["last_annotated_frame"] is not None:
            annotated_placeholder.image(
                bgr_to_rgb(st.session_state["last_annotated_frame"]),
                caption=f"Last processed frame · {uploaded_video.name}",
                width="stretch",
                output_format="JPEG",
            )
            fps_placeholder.caption(f"Last FPS: {st.session_state['last_fps']:.1f}")
        if st.session_state["last_fusion"] is not None:
            render_dashboard(st.session_state["last_fusion"], st.session_state["last_fps"])
        else:
            badge_ph.markdown(
                '<span class="threat-badge badge-LOW">STANDBY</span>',
                unsafe_allow_html=True,
            )
        render_log(st.session_state["alert_log"])

# ── Idle state ─────────────────────────────────────────────────
else:
    with col_feed:
        if use_webcam:
            st.info("📷 Click **Take photo** above (or allow camera) to start detection.")
        else:
            st.info("📂 Upload a video file in the sidebar to begin.")

    # Still render log if we have history
    render_log(st.session_state["alert_log"])

    # Default badge
    badge_ph.markdown(
        '<span class="threat-badge badge-LOW">STANDBY</span>',
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════

st.divider()
st.markdown(
    '<p style="font-size:0.7rem;color:#334155;text-align:center;">'
    'Parallel Threat Detection · YOLOv8 + MediaPipe · '
    'Face Analyser · Pose Analyser · Hand-Weapon Analyser · '
    'All three run in background daemon threads'
    '</p>',
    unsafe_allow_html=True,
)