# fusion.py - Three-signal vote (face, voice tone, spoken words)
#
# Each signal is turned into one of three states, then the majority wins.
# If the signals all disagree, the personal stress level breaks the tie.

STATE_OF_EMOTION = {
    "neutral": "Calm", "calm": "Calm", "happy": "Calm",
    "angry": "Tense", "disgust": "Tense",
    "fear": "Distressed", "fearful": "Distressed", "sad": "Distressed",
    # "surprise" / "surprised" has no clear state, so that signal abstains
}

STATE_OF_TEXT = {
    "Calm words": "Calm",
    "Aggressive words": "Tense",
    "Commanding words": "Tense",
    "Distress words": "Distressed",
    # "Neutral" abstains
}

TENSE_ORDER = ["Tense", "Distressed", "Calm"]   # used when stress is high


def emotion_state(emotion):
    if not emotion:
        return None
    return STATE_OF_EMOTION.get(emotion.lower())


def text_state(label):
    if not label:
        return None
    return STATE_OF_TEXT.get(label)


def fuse_signals(face_emotion, voice_emotion, text_label=None, stress=None):
    """Return (state, detail, all_agree).

    state     : 'Calm', 'Tense', 'Distressed', 'Mixed signals' or 'Awaiting signal'
    detail    : short explanation shown under the state
    all_agree : True when every available signal gives the same state
    """
    votes = []
    for source, state in (("face", emotion_state(face_emotion)),
                          ("voice", emotion_state(voice_emotion)),
                          ("words", text_state(text_label))):
        if state is not None:
            votes.append((source, state))

    if not votes:
        return "Awaiting signal", "", False

    counts = {}
    for _, state in votes:
        counts[state] = counts.get(state, 0) + 1
    best = max(counts.values())
    leaders = [s for s, n in counts.items() if n == best]
    total = len(votes)

    if len(votes) == 1:
        return votes[0][1], f"Only {votes[0][0]} available", False

    if len(leaders) == 1:
        state = leaders[0]
        if best == total:
            return state, f"All {total} signals agree", True
        outliers = [src for src, st in votes if st != state]
        return state, f"{best} of {total} agree ({', '.join(outliers)} differs)", False

    # Tie: use the stress level to decide
    if stress is not None:
        if stress >= 1.8:
            for state in TENSE_ORDER:
                if state in leaders and state != "Calm":
                    return state, "Signals differ - decided by high stress", False
        elif stress < 0.8 and "Calm" in leaders:
            return "Calm", "Signals differ - decided by low stress", False
    return "Mixed signals", "Signals disagree", False
