import streamlit as st
import cv2
import threading
import queue
import time

from models import load_models
from styles import inject_css
from inference import detect_face_emotion, record_and_predict, fuse_emotions, audio_result_queue, vocal_stress_queue, transcript_queue, generic_vocal_queue, set_vocal_baseline
from fusion import fuse_signals
from baselines import GENERIC_FACE_BASELINE
import html
from calibration import capture_baseline, capture_vocal_baseline, record_until_silence
import numpy as np
from datetime import datetime
from storage import init_db, log_session_start, log_reading
from calibration import capture_baseline, capture_vocal_baseline, record_until_silence, extract_facial_features, normalize_features, stress_score_from_zscores


NEUTRAL_SCRIPT = "The quick brown fox jumps over the lazy dog while everything around it stays calm and ordinary."

def run_calibration(cap, frame_placeholder, face_seconds=5):
    calib_placeholder = st.empty()
    calib_placeholder.info(f"Calibrating... please stay neutral and quiet for {face_seconds} seconds.")
    neutral_frames = []
    start = time.time()
    while time.time() - start < face_seconds:
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            neutral_frames.append(frame_rgb)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        time.sleep(0.1)
    face_baseline = capture_baseline(neutral_frames)

    calib_placeholder.markdown(f"""
    <div class="card"><div class="card-label">Voice Calibration</div>
    <div class="emotion-sub">Please read this sentence aloud:</div>
    <div class="emotion-value" style="font-size:1.1rem;">{NEUTRAL_SCRIPT}</div></div>
    """, unsafe_allow_html=True)

    neutral_audio = record_until_silence()
    neutral_audio = np.nan_to_num(neutral_audio, nan=0.0, posinf=0.0, neginf=0.0)

    calib_placeholder.markdown("""
    <div class="card"><div class="card-label">Voice Calibration</div>
    <div class="emotion-value">Processing...</div></div>
    """, unsafe_allow_html=True)

    vocal_baseline = capture_vocal_baseline([neutral_audio])

    calib_placeholder.empty()
    return face_baseline, vocal_baseline

def interpret_stress(face_stress, vocal_stress):
    def phrase(value, modality):
        if value < 0.8:
            return f"{modality} looks like their normal calm state"
        elif value < 1.8:
            return f"{modality} is a little different from usual"
        else:
            return f"{modality} is notably different from their normal"

    face_phrase = phrase(face_stress, "Face")
    vocal_phrase = phrase(vocal_stress, "Voice") if vocal_stress > 0 else "Voice hasn't been heard yet"
    return f"{face_phrase}. {vocal_phrase}."

def stress_level_label(rolling_stress):
    if rolling_stress < 0.8:
        return "Calm", "stress-low"
    elif rolling_stress < 1.8:
        return "Mild deviation", "stress-mid"
    elif rolling_stress < 3.0:
        return "Elevated", "stress-mid"
    else:
        return "High", "stress-high"

def stress_color(value):
    if value < 0.8:
        return "#4CAF50"
    if value < 1.8:
        return "#F2C94C"
    if value < 3.0:
        return "#F2994A"
    return "#EB5757"

WORD_TONES = {
    "Aggressive words": ("#C62828", "#FDECEA"),
    "Commanding words": ("#E65100", "#FFF3E0"),
    "Distress words": ("#6A1B9A", "#F3E5F5"),
    "Calm words": ("#2E7D32", "#E8F5E9"),
}

def main():
    st.set_page_config(page_title="De-Escalation Model", layout="wide", initial_sidebar_state="collapsed")
    inject_css()

    init_db()

    if "session_id" not in st.session_state:
        st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.markdown("""
    <div class="app-header">
        <span class="app-title">De-Escalation Model</span>
        <span class="app-subtitle">Real-time multimodal emotion recognition</span>
    </div>
    """, unsafe_allow_html=True)

    face_model, audio_model = load_models()

    col1, col2, col3 = st.columns([5, 3, 3])

    with col1:
        st.markdown('<div class="card-label">Live Feed</div>', unsafe_allow_html=True)
        frame_placeholder = st.empty()

    with col2:
        st.markdown('<div class="card-label" style="margin-bottom:0.75rem">Face</div>', unsafe_allow_html=True)
        face_emotion_placeholder = st.empty()

        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

        st.markdown('<div class="card-label" style="margin-bottom:0.75rem">Voice</div>', unsafe_allow_html=True)
        audio_emotion_placeholder = st.empty()

    with col3:
        st.markdown('<div class="card-label" style="margin-bottom:0.75rem">Fused Output</div>', unsafe_allow_html=True)
        fused_placeholder = st.empty()

        st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)
        if "running" not in st.session_state:
            st.session_state.running = True

        if st.session_state.running:
            if st.button("Stop session"):
                st.session_state.running = False
                st.rerun()
        else:
            if st.button("Start session"):
                st.session_state.running = True
                if "face_baseline" in st.session_state:
                    del st.session_state["face_baseline"]
                if "vocal_baseline" in st.session_state:
                    del st.session_state["vocal_baseline"]
                st.rerun()


    cap = cv2.VideoCapture(0)

    if "face_baseline" not in st.session_state:
        face_baseline, vocal_baseline = run_calibration(cap, frame_placeholder)
        st.session_state.face_baseline = face_baseline
        st.session_state.vocal_baseline = vocal_baseline
        set_vocal_baseline(vocal_baseline)   # the audio thread must judge THIS person
        if face_baseline is None:
            st.warning("No face was found during calibration, so face stress is unavailable. "
                       "Click Stop session, then Start session, and keep your face in view.")
        log_session_start(st.session_state.session_id, face_baseline, vocal_baseline)

    if "audio_thread_started" not in st.session_state:
        audio_thread = threading.Thread(target=record_and_predict, args=(audio_model, st.session_state.vocal_baseline), daemon=True)
        audio_thread.start()
        st.session_state.audio_thread_started = True

    current_audio_emotion = None

    current_face_confidence = 0.0
    prev_time = time.time()

    frame_counter = 0
    last_face_stress = 0.0

    current_vocal_stress = 0.0
    current_transcript = ""
    current_tension = ""
    current_transcript_time = 0.0
    pending_text = None
    lines = []        # finished sentences, newest last
    partial = ""      # sentence still being spoken
    last_generic_face = 0.0
    current_generic_vocal = 0.0
    last_log_time = 0.0

    from collections import deque
    stress_window = deque(maxlen=30)
    last_html = {}

    def show(placeholder, key, markup):
        if last_html.get(key) != markup:
            placeholder.markdown(markup, unsafe_allow_html=True)
            last_html[key] = markup

    spark = deque(maxlen=40)   # one value every 0.5 s = last 20 seconds
    card_counter = 0

    chart_counter = 0

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            st.error("Cannot access webcam.")
            break

        result = detect_face_emotion(frame, face_model)
        face_emotion, face_confidence, annotated_frame = result

        frame_counter += 1
        if frame_counter % 5 == 0:
            frame_rgb_for_stress = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            raw = extract_facial_features(frame_rgb_for_stress)
            if raw is not None:   # keep the last value when no face mesh is found
                fs = stress_score_from_zscores(normalize_features(raw, st.session_state.face_baseline))
                gfs = stress_score_from_zscores(normalize_features(raw, GENERIC_FACE_BASELINE))
                if not (np.isnan(fs) or np.isinf(fs)):
                    last_face_stress = fs
                if not (np.isnan(gfs) or np.isinf(gfs)):
                    last_generic_face = gfs
        face_stress = last_face_stress

        try:
            current_audio_emotion = audio_result_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            v = vocal_stress_queue.get_nowait()
            if not (np.isnan(v) or np.isinf(v)):
                current_vocal_stress = v
        except queue.Empty:
            pass

        try:
            g = generic_vocal_queue.get_nowait()
            if not (np.isnan(g) or np.isinf(g)):
                current_generic_vocal = g
        except queue.Empty:
            pass

        try:
            while True:      # take everything waiting in the queue
                kind, text, label, _ = transcript_queue.get_nowait()
                if kind == "final":
                    lines.append((text, label))
                    lines = lines[-6:]
                    partial = ""
                    # keep every sentence for the database, even if two arrive together
                    pending_text = ((pending_text[0] + " " + text) if pending_text else text, label)
                    current_transcript, current_tension = text, label
                    current_transcript_time = time.time()
                elif kind == "partial":
                    partial = text
                    current_transcript, current_tension = text, label
                    current_transcript_time = time.time()
                else:        # "clear": nothing usable was heard
                    partial = ""
        except queue.Empty:
            pass

        combined_stress = (face_stress + current_vocal_stress) / 2
        if np.isnan(combined_stress) or np.isinf(combined_stress):
            combined_stress = 0.0
        stress_window.append(combined_stress)
        rolling_stress = float(np.mean(stress_window))

        # Three-signal vote: face + voice tone + spoken words (words count for 8 seconds)
        words_fresh = bool(current_transcript) and (time.time() - current_transcript_time) < 8
        fused, fused_detail, confirmed = fuse_signals(
            face_emotion, current_audio_emotion,
            current_tension if words_fresh else None, rolling_stress
        )

        # Save about twice a second (saving every frame is slow)
        now = time.time()
        if now - last_log_time >= 0.5:
            last_log_time = now
            spark.append(rolling_stress)
            text_to_log, tension_to_log = pending_text if pending_text else (None, None)
            pending_text = None
            try:
                log_reading(
                    st.session_state.session_id,
                    face_stress, current_vocal_stress, combined_stress,
                    face_emotion, current_audio_emotion,
                    text_to_log, tension_to_log,
                    last_generic_face, current_generic_vocal
                )
            except Exception as e:
                print(f"Could not save reading: {e}")

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        print(f"FPS: {fps:.1f}")

        frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        # Update the three cards about 3 times a second (lighter than every frame)
        card_counter += 1
        if card_counter % 3 == 0:
            face_conf_pct = int((face_confidence or 0) * 100)
            show(face_emotion_placeholder, "face", f"""
            <div class="card">
                <div class="emotion-value">{face_emotion or "—"}</div>
                <div class="emotion-sub">{"Detected" if face_emotion else "No face detected"} · stress {face_stress:.1f}</div>
                <div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{face_conf_pct}%"></div></div>
            </div>
            """)

            # Voice card: a live transcript. Finished sentences are black, the sentence
            # being spoken is grey, and the latest label is a coloured chip.
            if lines or partial:
                word_color, chip_bg = WORD_TONES.get(current_tension, ("#555555", "#EEEEEE"))
                shown = "".join(
                    f'<div style="font-size:1.3rem;font-weight:500;line-height:1.35;color:#1A1A1A;margin-bottom:0.3rem">'
                    f'{html.escape(text)}</div>'
                    for text, _ in lines[-4:]
                )
                if partial:
                    shown += (f'<div style="font-size:1.3rem;font-weight:500;line-height:1.35;color:#8A8A8A;'
                              f'font-style:italic">{html.escape(partial)} …</div>')
                words_html = (
                    f'<div style="min-height:9rem">{shown}</div>'
                    f'<span style="display:inline-block;margin-top:0.5rem;padding:0.25rem 0.8rem;border-radius:999px;'
                    f'font-size:0.85rem;font-weight:600;color:{word_color};background:{chip_bg}">'
                    f'{html.escape(current_tension)}</span>'
                    f'<span style="margin-left:0.6rem;font-size:0.8rem;color:#888">'
                    f'{min(99, int(time.time() - current_transcript_time))}s ago</span>'
                )
            else:
                words_html = ('<div style="font-size:1.3rem;font-weight:500;line-height:1.35;color:#BBBBBB;'
                              'min-height:9rem">Listening…</div>')
            show(audio_emotion_placeholder, "voice", f"""
            <div class="card">
                <div class="card-label">Live transcript</div>
                {words_html}
                <div class="emotion-sub" style="margin-top:0.75rem">Voice tone: {current_audio_emotion or "—"} · stress {current_vocal_stress:.1f}</div>
                <div class="status-row">
                    <div class="status-dot {'inactive' if not current_audio_emotion else ''}"></div>
                    <span class="status-text">{"Analyzing 3s windows" if not current_audio_emotion else "Active"}</span>
                </div>
            </div>
            """)

            # Fused card: final state, stress gauge and a 20 second stress history
            level, _ = stress_level_label(rolling_stress)
            gauge_color = stress_color(rolling_stress)
            gauge_pct = int(min(rolling_stress / 3.0, 1.0) * 100)
            bars_html = "".join(
                f'<div style="flex:none;width:5px;height:{max(3, int(min(v / 3.0, 1.0) * 40))}px;'
                f'background:{stress_color(v)};border-radius:1px"></div>'
                for v in spark
            )
            detail_color = "#4CAF50" if confirmed else "#999"
            detail_html = f'<div class="fused-confirmed" style="color:{detail_color}">{html.escape(fused_detail)}</div>' if fused_detail else ''
            show(fused_placeholder, "fused", f"""
            <div class="fused-card">
                <div class="fused-value">{html.escape(fused)}</div>
                {detail_html}
                <div style="margin-top:1rem">
                    <div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#999">
                        <span>Stress vs your own baseline</span>
                        <span style="color:{gauge_color};font-weight:600">{level} · {rolling_stress:.1f}</span>
                    </div>
                    <div style="height:6px;background:#333;border-radius:3px;margin-top:0.4rem">
                        <div style="width:{gauge_pct}%;height:6px;background:{gauge_color};border-radius:3px"></div>
                    </div>
                    <div style="display:flex;align-items:flex-end;gap:2px;height:40px;margin-top:0.9rem;overflow:hidden">{bars_html}</div>
                    <div style="font-size:0.7rem;color:#777;margin-top:0.3rem">Last 20 seconds</div>
                </div>
            </div>
            """)

        time.sleep(0.03)

    cap.release()

if __name__ == "__main__":
    main()