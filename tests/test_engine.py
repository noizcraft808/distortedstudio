"""
End-to-End Verification Suite for V7 Arrangement Intelligence Engine
Tests Bar Density/Energy Map, 8+ Bar Boredom Detection, Frequency/Shape Gaps,
4-Level Suggestions, Stemless Level 1-2 Cap, Tape-Stop DSP, and Key-Aware MIDI.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dsp import (
    AudioStem,
    analyze_musical_features,
    apply_tape_stop_effect,
    build_arrangement_plan,
    prepare_stems,
)


def run_tests():
    sr = 48000
    dur = 16.0  # ~9+ bars at 140 BPM so boredom detector triggers on static loop
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    kick = 0.6 * np.sin(2.0 * np.pi * 55.0 * t) * np.exp(-(t % 0.5) * 14.0)
    mel = 0.25 * np.sin(2.0 * np.pi * 392.0 * t)
    stems = prepare_stems([
        AudioStem("Kick_Main", "Kick_Main.wav", np.vstack([kick, kick]), sr),
        AudioStem("Melody_Keys", "Melody_Keys.wav", np.vstack([mel, mel]), sr),
    ])
    analysis = analyze_musical_features(stems)

    # Full stem mode (Level 4)
    plan_full = build_arrangement_plan(
        stems, analysis, genre="trap", max_intervention_level=4, stemless_mode=False, platform="youtube_type"
    )
    assert plan_full["effective_max_level"] == 4
    assert len(plan_full["density_energy_map"]["bars"]) >= 8
    assert len(plan_full["density_energy_map"]["boredom_spans"]) >= 1
    assert plan_full["midi_suggestions"]["similarity_check_passed"] is True

    # Stemless mode must cap at Level 2!
    plan_stemless = build_arrangement_plan(
        stems, analysis, genre="trap", max_intervention_level=4, stemless_mode=True, platform="beat_store"
    )
    assert plan_stemless["effective_max_level"] == 2 and plan_stemless["stemless_capped"] is True

    # Tape stop DSP
    stopped = apply_tape_stop_effect(stems[1].audio, sr, start_sec=2.0, duration_sec=0.35)
    assert stopped.shape == stems[1].audio.shape

    print(
        f"ALL V7 ARRANGEMENT TESTS PASSED | Bars={len(plan_full['density_energy_map']['bars'])} | "
        f"BoredomSpans={plan_full['density_energy_map']['boredom_spans']} | "
        f"StemlessCap={plan_stemless['effective_max_level']}"
    )


if __name__ == "__main__":
    run_tests()
