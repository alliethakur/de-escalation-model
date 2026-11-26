# pages/Session_Report.py - Review a finished session from sessions.db
# Streamlit shows this page in the sidebar automatically (open the sidebar with the ">" arrow).
# It only reads saved data, so it cannot slow down the live camera page.
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from baselines import ELEVATED_THRESHOLD as ELEVATED
except Exception:
    ELEVATED = 1.8

try:
    from styles import inject_css
except Exception:
    inject_css = None


def find_db():
    for candidate in (Path("sessions.db"), Path(__file__).resolve().parent.parent / "sessions.db"):
        if candidate.exists():
            return candidate.resolve()
    return None


def connect(db_path):
    return sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)


@st.cache_data(ttl=5)
def load_sessions(db_path):
    with connect(Path(db_path)) as conn:
        return pd.read_sql_query(
            "SELECT s.session_id, s.started_at, COUNT(r.id) AS n "
            "FROM sessions s LEFT JOIN readings r ON r.session_id = s.session_id "
            "GROUP BY s.session_id ORDER BY s.session_id DESC", conn)


@st.cache_data(ttl=5)
def load_readings(db_path, session_id=None):
    with connect(Path(db_path)) as conn:
        if session_id is None:
            return pd.read_sql_query("SELECT * FROM readings", conn)
        return pd.read_sql_query("SELECT * FROM readings WHERE session_id = ?", conn, params=(session_id,))


def generic_combined(df):
    if "generic_face_stress" not in df or "generic_vocal_stress" not in df:
        return None
    if not (df["generic_face_stress"].notna().any() and df["generic_vocal_stress"].notna().any()):
        return None
    return (df["generic_face_stress"].fillna(0) + df["generic_vocal_stress"].fillna(0)) / 2


def main():
    st.set_page_config(page_title="Session Report", layout="wide")
    if inject_css:
        inject_css()
    st.title("Session Report")
    st.caption("Stress is measured against each person's own calm baseline. "
               "0-0.8 calm, 0.8-1.8 mild change, 1.8-3 elevated, above 3 high.")

    db_path = find_db()
    if db_path is None:
        st.info("No sessions.db found yet. Run a session on the main page first.")
        return
    sessions = load_sessions(str(db_path))
    sessions = sessions[sessions["n"] >= 10]
    if sessions.empty:
        st.info("No finished sessions yet. Run the main page for at least a few seconds first.")
        return

    labels = {row.session_id: f"{row.session_id}  ({row.n} readings)" for row in sessions.itertuples()}
    session_id = st.selectbox("Session", list(labels), format_func=lambda s: labels[s])
    df = load_readings(str(db_path), session_id).copy()
    df["ts"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    if df.empty:
        st.info("This session has no readable data.")
        return

    duration = (df["ts"].iloc[-1] - df["ts"].iloc[0]).total_seconds()
    combined = df["combined_stress"].fillna(0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duration", f"{int(duration // 60)}m {int(duration % 60)}s")
    c2.metric("Readings", len(df))
    c3.metric("Average stress", f"{combined.mean():.2f}")
    c4.metric("Time elevated", f"{(combined >= ELEVATED).mean() * 100:.0f}%")

    # ---- Timeline: personal vs generic baseline ----
    st.subheader("Stress timeline")
    timeline = pd.DataFrame({"Your own baseline": combined.values}, index=df["ts"])
    generic = generic_combined(df)
    if generic is not None:
        timeline["Generic baseline"] = generic.values
    timeline = timeline.resample("1s").mean().interpolate(limit_direction="both")
    timeline = timeline.rolling(5, min_periods=1).mean()
    timeline.index = (timeline.index - timeline.index[0]).total_seconds()
    timeline.index.name = "Seconds"
    st.line_chart(timeline)
    if generic is None:
        st.caption("This session was recorded before the generic-baseline comparison was added.")

    # ---- Bias comparison across sessions ----
    st.subheader("Personal vs generic baseline")
    st.write("Same readings, judged two ways. In a calm session, every reading flagged as elevated "
             "is a false alarm. A generic baseline wrongly flags people whose natural face or voice "
             "differs from the average. A personal baseline adapts to them.")
    everything = load_readings(str(db_path))
    gen_all = generic_combined(everything)
    if gen_all is None:
        st.info("Run a new session to collect this comparison.")
    else:
        everything = everything.assign(personal=everything["combined_stress"].fillna(0), generic=gen_all)
        everything = everything[everything["generic_face_stress"].notna()]
        table = everything.groupby("session_id").agg(
            readings=("personal", "size"),
            personal_flagged=("personal", lambda s: (s >= ELEVATED).mean() * 100),
            generic_flagged=("generic", lambda s: (s >= ELEVATED).mean() * 100),
            personal_avg=("personal", "mean"),
            generic_avg=("generic", "mean"),
        ).round(2)
        table = table[table["readings"] >= 10].sort_index(ascending=False)
        table.columns = ["Readings", "Flagged: personal %", "Flagged: generic %",
                         "Avg stress: personal", "Avg stress: generic"]
        st.dataframe(table, use_container_width=True)
        if not table.empty:
            st.caption(f"Across these sessions, the generic baseline flagged "
                       f"{table['Flagged: generic %'].mean():.0f}% of readings as elevated; "
                       f"the personal baseline flagged {table['Flagged: personal %'].mean():.0f}%. "
                       f"Use calm sessions for a fair comparison.")

    # ---- Emotions ----
    st.subheader("Emotions detected")
    left, right = st.columns(2)
    with left:
        st.caption("Face")
        faces = df["face_emotion"].dropna().value_counts()
        if faces.empty:
            st.write("No face emotion recorded.")
        else:
            st.bar_chart(faces)
    with right:
        st.caption("Voice tone")
        voices = df["audio_emotion"].dropna().value_counts()
        if voices.empty:
            st.write("No voice emotion recorded.")
        else:
            st.bar_chart(voices)

    # ---- What was said ----
    st.subheader("What was said")
    if "transcript" in df and df["transcript"].notna().any():
        said = df[df["transcript"].fillna("") != ""][["ts", "transcript", "tension"]]
        said = said.rename(columns={"ts": "Time", "transcript": "Words", "tension": "Word analysis"})
        st.dataframe(said, use_container_width=True, hide_index=True)
    else:
        st.info("No speech was recorded in this session.")


main()
