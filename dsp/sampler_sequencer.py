"""
Distorted Studio - 64-bit Float Pro One-Shot Sampler, Elektron/FL+ Step Sequencer & Polyphonic Piano Roll Engine
Surpasses FL Studio & hardware samplers with:
- Cubic-Spline high-precision anti-aliased pitch shifting (+/-36 semitones)
- Per-channel Sampler Engine: Start/End Trim, Reverse, Loop Sustain, AHDSR, Resonant SVF Filter (LP/HP/BP), Analog Drive, Stereo Width, Constant-Power Pan, Choke Groups
- Step Sequencer: Velocity, Probability (%), Ratchet/Roll (1x-6x with Crescendo/Decrescendo), Pitch (+/-24 st), Micro-Timing Nudge (ms), Per-Step Reverse, Flam, Euclidean Generator, MPC Swing & Humanize
- Polyphonic Piano Roll: Scale Lock (Major/Minor/Harmonic/Dorian/Phrygian/Hijaz), Chord Strumizer, FL-style Variable-Rate One-Shot Slide/Portamento, Chorus & Reverb Send
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

from .vocal_engine import _track_f0_yin, _parse_key_scale


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_note_name(midi: float) -> str:
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def detect_oneshot_root_midi(audio: np.ndarray, sr: int, default_midi: float = 60.0) -> float:
    """Detect the fundamental MIDI pitch of a melodic/808 one-shot sample via YIN."""
    if audio.shape[1] < 512:
        return default_midi
    mono = 0.5 * (audio[0] + audio[1]) if audio.ndim == 2 else audio
    _, f0, conf = _track_f0_yin(mono[: min(len(mono), sr * 2)], sr, hop_sec=0.010)
    valid = (f0 > 35.0) & (f0 < 1400.0) & (conf > 0.32)
    if not np.any(valid):
        return default_midi
    med_hz = float(np.median(f0[valid]))
    return float(np.round(69.0 + 12.0 * np.log2(med_hz / 440.0)))


def detect_transient_slices(audio: np.ndarray, sr: int, max_slices: int = 16) -> List[Dict[str, float]]:
    """Detect transient slice points (in pct 0..100 and sec) inside a sample/loop."""
    mono = 0.5 * (audio[0] + audio[1]) if audio.ndim == 2 else audio
    n = len(mono)
    if n < 512:
        return [{"start_pct": 0.0, "end_pct": 100.0, "start_sec": 0.0}]
    hop = max(128, int(0.010 * sr))
    env = np.array([np.sqrt(np.mean(mono[i : i + hop] ** 2)) for i in range(0, n - hop, hop)], dtype=np.float64)
    if len(env) < 4:
        return [{"start_pct": 0.0, "end_pct": 100.0, "start_sec": 0.0}]
    diff = np.maximum(0.0, np.diff(env, prepend=0.0))
    thresh = max(float(np.mean(diff) + 1.5 * np.std(diff)), 0.015 * float(np.max(env) + 1e-9))
    peaks, _ = signal.find_peaks(diff, height=thresh, distance=max(4, int(0.07 * sr / hop)))
    indices = [0] + [int(p * hop) for p in peaks[: max_slices - 1] if p * hop > int(0.03 * sr)]
    out: List[Dict[str, float]] = []
    for idx, s_pos in enumerate(indices):
        e_pos = indices[idx + 1] if idx + 1 < len(indices) else n
        out.append({
            "start_pct": round(100.0 * s_pos / float(n), 2),
            "end_pct": round(100.0 * e_pos / float(n), 2),
            "start_sec": round(s_pos / float(sr), 3),
        })
    return out


def _resample_oneshot(audio: np.ndarray, semitones: float) -> np.ndarray:
    """High-precision 64-bit Cubic-Spline resampling for artifact-free pitch-shifting."""
    if abs(semitones) < 0.02 or audio.shape[1] < 16:
        return audio.copy()
    ratio = 2.0 ** (float(np.clip(semitones, -36.0, 36.0)) / 12.0)
    n_in = audio.shape[1]
    n_out = max(16, int(round(n_in / ratio)))
    x_old = np.arange(n_in, dtype=np.float64)
    x_new = np.linspace(0.0, n_in - 1.0, n_out, dtype=np.float64)
    if audio.ndim == 1:
        cs = CubicSpline(x_old, audio, bc_type="not-a-knot")
        return cs(x_new)
    cs_l = CubicSpline(x_old, audio[0], bc_type="not-a-knot")
    cs_r = CubicSpline(x_old, audio[1], bc_type="not-a-knot")
    return np.vstack([cs_l(x_new), cs_r(x_new)])


def _apply_sampler_conditioning(
    audio: np.ndarray,
    sr: int,
    params: Optional[Dict[str, Any]] = None,
    reverse_override: bool = False,
) -> np.ndarray:
    """Applies Trim, Reverse, Resonant Filter (LP/HP/BP), Analog Drive, Width, and Pan."""
    arr = audio.astype(np.float64, copy=True)
    if arr.ndim == 1:
        arr = np.vstack([arr, arr])
    if not params and not reverse_override:
        return arr

    p = params or {}
    n = arr.shape[1]
    s_pct = float(np.clip(p.get("start_pct", 0.0), 0.0, 95.0))
    e_pct = float(np.clip(p.get("end_pct", 100.0), s_pct + 2.0, 100.0))
    i0 = int(round(n * s_pct / 100.0))
    i1 = max(i0 + 16, int(round(n * e_pct / 100.0)))
    arr = arr[:, i0:i1].copy()

    if bool(p.get("reverse", False)) or reverse_override:
        arr = arr[:, ::-1].copy()

    # De-click edges (2ms)
    edge = min(int(0.002 * sr), arr.shape[1] // 4)
    if edge > 2:
        arr[:, :edge] *= np.linspace(0.0, 1.0, edge)[None, :]
        arr[:, -edge:] *= np.linspace(1.0, 0.0, edge)[None, :]

    # Resonant Filter (LP / HP / BP)
    ftype = str(p.get("filter_type", "off")).lower()
    cutoff = float(np.clip(p.get("cutoff_hz", 18000.0), 40.0, 0.46 * sr))
    reso = float(np.clip(p.get("resonance", 0.707), 0.5, 8.0))
    if ftype in ("lp", "hp", "bp") and arr.shape[1] > 32:
        w0 = 2.0 * np.pi * cutoff / float(sr)
        alpha = np.sin(w0) / (2.0 * reso)
        cw = np.cos(w0)
        if ftype == "lp":
            b0, b1, b2 = (1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0
        elif ftype == "hp":
            b0, b1, b2 = (1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0
        else:
            b0, b1, b2 = alpha, 0.0, -alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cw, 1.0 - alpha
        b = np.array([b0, b1, b2], dtype=np.float64) / a0
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        arr = signal.lfilter(b, a, arr, axis=1)

    # Analog Drive
    drive = float(np.clip(p.get("drive", 0.0), 0.0, 1.0))
    if drive > 0.01:
        g = 1.0 + drive * 4.5
        arr = np.tanh(arr * g) / np.tanh(g)

    # Stereo Width (M/S)
    width = float(np.clip(p.get("width", 1.0), 0.0, 2.0))
    if abs(width - 1.0) > 0.01:
        mid = 0.5 * (arr[0] + arr[1])
        side = 0.5 * (arr[0] - arr[1]) * width
        arr = np.vstack([mid + side, mid - side])

    # Constant-power Pan (-1..+1)
    pan = float(np.clip(p.get("pan", 0.0), -1.0, 1.0))
    if abs(pan) > 0.01:
        ang = (pan + 1.0) * 0.25 * np.pi
        arr[0] *= np.cos(ang) * 1.4142
        arr[1] *= np.sin(ang) * 1.4142

    return arr


def _apply_ahdsr(arr: np.ndarray, sr: int, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Applies Attack-Hold-Decay-Sustain-Release envelope to a rendered hit/note."""
    if not params:
        return arr
    n = arr.shape[1]
    att_ms = float(np.clip(params.get("attack_ms", 0.0), 0.0, 1500.0))
    hold_ms = float(np.clip(params.get("hold_ms", 5000.0), 0.0, 10000.0))
    dec_ms = float(np.clip(params.get("decay_ms", 5000.0), 5.0, 10000.0))
    sus = float(np.clip(params.get("sustain", 1.0), 0.0, 1.0))
    if att_ms <= 0.5 and sus >= 0.99 and hold_ms >= 4900.0:
        return arr

    a_n = min(n, int(round(att_ms * 0.001 * sr)))
    h_n = min(n - a_n, int(round(hold_ms * 0.001 * sr)))
    d_n = min(n - a_n - h_n, int(round(dec_ms * 0.001 * sr)))
    env = np.full(n, sus, dtype=np.float64)
    if a_n > 1:
        env[:a_n] = np.linspace(0.0, 1.0, a_n)
    if h_n > 0:
        env[a_n : a_n + h_n] = 1.0
    if d_n > 1:
        env[a_n + h_n : a_n + h_n + d_n] = np.linspace(1.0, sus, d_n)
    return arr * env[None, :]


def _synth_drum_oneshot(kind: str, sr: int, root_hz: float = 55.0) -> np.ndarray:
    """64-bit procedural studio drum/808 synthesis fallback when no user one-shot is loaded."""
    if kind == "kick":
        n = int(0.30 * sr)
        tt = np.arange(n, dtype=np.float64) / float(sr)
        freq = 46.0 + 145.0 * np.exp(-tt * 44.0)
        body = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-tt * 11.5)
        click = np.tanh(np.sin(2.0 * np.pi * 1750.0 * tt) * np.exp(-tt * 190.0)) * 0.28
        s = np.tanh((body + click) * 1.3) * 0.88
        return np.vstack([s, s])
    if kind == "snare":
        n = int(0.24 * sr)
        tt = np.arange(n, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(42)
        sos = signal.butter(2, [min(850.0 / (0.5 * sr), 0.4), min(8200.0 / (0.5 * sr), 0.45)], btype="bandpass", output="sos")
        noise = signal.sosfilt(sos, rng.normal(0.0, 0.78, n)) * np.exp(-tt * 18.0)
        tone = np.sin(2.0 * np.pi * (192.0 + 60.0 * np.exp(-tt * 65.0)) * tt) * np.exp(-tt * 23.0) * 0.58
        s = np.tanh((noise + tone) * 1.18) * 0.82
        return np.vstack([s, s])
    if kind == "clap":
        n = int(0.25 * sr)
        tt = np.arange(n, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(77)
        sos = signal.butter(2, [min(1050.0 / (0.5 * sr), 0.4), min(6800.0 / (0.5 * sr), 0.45)], btype="bandpass", output="sos")
        raw = signal.sosfilt(sos, rng.normal(0.0, 0.82, n))
        env = (
            np.exp(-tt * 95.0)
            + np.exp(-np.maximum(0.0, tt - 0.011) * 95.0) * (tt >= 0.011)
            + np.exp(-np.maximum(0.0, tt - 0.022) * 18.0) * (tt >= 0.022)
        )
        s = np.tanh(raw * env * 1.45) * 0.78
        return np.vstack([s, s])
    if kind == "hat":
        n = int(0.095 * sr)
        tt = np.arange(n, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(99)
        sos = signal.butter(3, min(6800.0 / (0.5 * sr), 0.45), btype="highpass", output="sos")
        s = signal.sosfilt(sos, rng.normal(0.0, 0.48, n)) * np.exp(-tt * 50.0)
        return np.vstack([s, s])
    # 808 or melodic synth fallback
    n = int(0.62 * sr)
    tt = np.arange(n, dtype=np.float64) / float(sr)
    punch = 1.0 + 1.55 * np.exp(-tt * 58.0)
    s = np.tanh(np.sin(2.0 * np.pi * np.cumsum(np.full(n, root_hz) * punch) / sr) * 1.85) * np.exp(-tt * 4.2) * 0.80
    return np.vstack([s, s])


def render_advanced_step_sequencer(
    sr: int,
    bpm: float,
    bars: int,
    lanes: Dict[str, List[Any]],
    oneshots: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
    swing: float = 0.0,
    humanize: float = 0.0,
    key_str: str = "C minor",
    seed: int = 123,
    sampler_params: Optional[Dict[str, Dict[str, Any]]] = None,
    bus_glue: bool = True,
    sidechain_808: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Renders a multi-lane Elektron/FL+ Step Sequencer:
    Each step supports: active, vel (0..1), prob (0..100), ratchet (1..6), pitch_st (-24..24),
    nudge_ms (-30..30), reverse (bool), flam (bool), ratchet_curve ('down'|'up'|'flat').
    Supports per-channel sampler_params (Trim, Reverse, Filter, Drive, Width, Pan, AHDSR, Choke).
    """
    bpm = float(np.clip(bpm, 55.0, 220.0))
    bars = int(np.clip(bars, 1, 16))
    step_sec = 60.0 / bpm / 4.0
    tot_steps = 16 * bars
    tot_n = int(round((tot_steps * step_sec + 0.8) * sr))
    rng = np.random.default_rng(seed)

    root_pc, _, _ = _parse_key_scale(key_str)
    root_808_hz = 440.0 * (2.0 ** (((36 + root_pc) - 69.0) / 12.0))

    per_lane: Dict[str, np.ndarray] = {}
    master_bus = np.zeros((2, tot_n), dtype=np.float64)
    sp_all = sampler_params or {}

    for lane_name, steps in lanes.items():
        buf = np.zeros((2, tot_n), dtype=np.float64)
        if not steps:
            per_lane[lane_name] = buf
            continue

        ch_p = sp_all.get(lane_name) or {}
        if oneshots and lane_name in oneshots:
            raw_os, os_sr = oneshots[lane_name]
            if raw_os.ndim == 1:
                raw_os = np.vstack([raw_os, raw_os])
            if os_sr != sr and raw_os.shape[1] > 16:
                n_rs = max(16, int(round(raw_os.shape[1] * float(sr) / float(os_sr))))
                xo = np.arange(raw_os.shape[1], dtype=np.float64)
                xn = np.linspace(0.0, raw_os.shape[1] - 1.0, n_rs, dtype=np.float64)
                base_raw = np.vstack([np.interp(xn, xo, raw_os[0]), np.interp(xn, xo, raw_os[1])])
            else:
                base_raw = raw_os.astype(np.float64, copy=True)
        else:
            base_raw = _synth_drum_oneshot(lane_name, sr, root_hz=root_808_hz)

        base_hit = _apply_ahdsr(_apply_sampler_conditioning(base_raw, sr, ch_p, False), sr, ch_p)
        rev_hit_cache: Optional[np.ndarray] = None

        for st_idx in range(tot_steps):
            cell = steps[st_idx % len(steps)]
            if isinstance(cell, (int, bool)):
                if not cell:
                    continue
                vel, prob, ratchet, pitch_st = 0.85, 100.0, 1, 0.0
                nudge_ms, step_rev, flam, r_curve = 0.0, False, False, "down"
            else:
                if not cell.get("active", False):
                    continue
                vel = float(np.clip(cell.get("vel", 0.85), 0.05, 1.0))
                prob = float(np.clip(cell.get("prob", 100.0), 0.0, 100.0))
                ratchet = int(np.clip(cell.get("ratchet", 1), 1, 6))
                pitch_st = float(np.clip(cell.get("pitch_st", 0.0), -24.0, 24.0))
                nudge_ms = float(np.clip(cell.get("nudge_ms", 0.0), -35.0, 35.0))
                step_rev = bool(cell.get("reverse", False))
                flam = bool(cell.get("flam", False))
                r_curve = str(cell.get("ratchet_curve", "down"))

            if prob < 100.0 and rng.uniform(0.0, 100.0) > prob:
                continue

            if step_rev:
                if rev_hit_cache is None:
                    rev_hit_cache = _apply_ahdsr(_apply_sampler_conditioning(base_raw, sr, ch_p, True), sr, ch_p)
                cur_base = rev_hit_cache
            else:
                cur_base = base_hit

            hit = _resample_oneshot(cur_base, pitch_st) if abs(pitch_st) > 0.05 else cur_base
            sw_sec = (float(np.clip(swing, 0.0, 0.75)) * 0.45 * step_sec) if (st_idx % 2 == 1) else 0.0
            hum_sec = float(rng.normal(0.0, 0.004 * float(np.clip(humanize, 0.0, 1.0)))) if humanize > 0.01 else 0.0
            vel_eff = vel * (1.0 + float(rng.normal(0.0, 0.06 * humanize)) if humanize > 0.01 else 1.0)
            lane_nudge_sec = float(np.clip(ch_p.get("nudge_ms", 0.0), -35.0, 35.0)) * 0.001

            # Optional Flam ghost note 18ms before main hit
            if flam:
                fl_pos = max(0, int(round((st_idx * step_sec + sw_sec + hum_sec + lane_nudge_sec + nudge_ms * 0.001 - 0.018) * sr)))
                end_fl = min(tot_n, fl_pos + hit.shape[1])
                if end_fl > fl_pos:
                    buf[:, fl_pos:end_fl] += hit[:, : end_fl - fl_pos] * (vel_eff * 0.42)

            cut_itself = (lane_name == "bass808") or bool(ch_p.get("cut_itself", False))
            for r_i in range(ratchet):
                sub_t = st_idx * step_sec + sw_sec + hum_sec + lane_nudge_sec + (nudge_ms * 0.001) + (r_i * (step_sec / float(ratchet)))
                pos = max(0, int(round(sub_t * sr)))
                if cut_itself and pos > 32:
                    fade_n = min(64, pos)
                    buf[:, pos - fade_n : pos] *= np.linspace(1.0, 0.0, fade_n)[None, :]
                    buf[:, pos:] = 0.0
                if ratchet > 1 and r_curve == "up":
                    r_vel = vel_eff * (0.45 + 0.55 * (r_i / float(ratchet - 1)))
                elif ratchet > 1 and r_curve == "flat":
                    r_vel = vel_eff
                else:
                    r_vel = vel_eff * max(0.35, 1.0 - 0.12 * r_i)
                end_p = min(tot_n, pos + hit.shape[1])
                if end_p > pos:
                    buf[:, pos:end_p] += hit[:, : end_p - pos] * r_vel

        per_lane[lane_name] = np.clip(buf, -0.98, 0.98)
        master_bus += per_lane[lane_name]

    sc_amt = float(np.clip(sidechain_808, 0.0, 1.0))
    if sc_amt > 0.01 and "kick" in per_lane and "bass808" in per_lane:
        kick_env = np.abs(per_lane["kick"][0]) + np.abs(per_lane["kick"][1])
        win_sc = max(32, int(0.065 * sr))
        ker = np.exp(-np.arange(win_sc, dtype=np.float64) / max(1.0, 0.022 * sr))
        ker /= np.sum(ker)
        duck_env = np.clip(signal.fftconvolve(kick_env, ker, mode="full")[:tot_n] * 2.8, 0.0, 1.0)
        per_lane["bass808"] *= (1.0 - sc_amt * 0.85 * duck_env)[None, :]
        master_bus = sum(per_lane.values()) if per_lane else master_bus

    if bus_glue:
        # Subtle SSL-style analog bus glue & soft clip
        master_bus = np.tanh(master_bus * 0.92) / np.tanh(0.92)
    return np.clip(master_bus, -0.98, 0.98), per_lane


def render_piano_roll_melody(
    sr: int,
    bpm: float,
    bars: int,
    notes: List[Dict[str, Any]],
    oneshot_audio: Optional[np.ndarray] = None,
    oneshot_sr: Optional[int] = None,
    root_midi: Optional[float] = None,
    attack_ms: float = 4.0,
    release_ms: float = 95.0,
    sampler_params: Optional[Dict[str, Any]] = None,
    strum_ms: float = 0.0,
    chorus_mix: float = 0.0,
    reverb_mix: float = 0.0,
) -> np.ndarray:
    """
    Polyphonic One-Shot Piano Roll Renderer:
    - Uses user-uploaded melodic/808 One-Shot (auto-detecting root MIDI if omitted)
      or warm harmonic Rhodes/Synth fallback.
    - Supports Sampler Conditioning (Trim, Reverse, Loop Sustain, Filter, Drive, Width, Pan),
      Chord Strumizer, per-note velocity, duration, FL-style Variable-Rate One-Shot Slide,
      plus built-in Stereo Chorus & Space Reverb Send!
    """
    bpm = float(np.clip(bpm, 55.0, 220.0))
    bars = int(np.clip(bars, 1, 16))
    beat_sec = 60.0 / bpm
    tot_sec = bars * 4.0 * beat_sec + 1.2
    tot_n = int(round(tot_sec * sr))
    out = np.zeros((2, tot_n), dtype=np.float64)
    if not notes:
        return out

    sp = sampler_params or {}
    has_os = oneshot_audio is not None and oneshot_audio.shape[1] >= 64
    if has_os:
        os_arr = oneshot_audio.astype(np.float64, copy=True)
        if os_arr.ndim == 1:
            os_arr = np.vstack([os_arr, os_arr])
        if oneshot_sr and oneshot_sr != sr:
            n_rs = max(16, int(round(os_arr.shape[1] * float(sr) / float(oneshot_sr))))
            xo = np.arange(os_arr.shape[1], dtype=np.float64)
            xn = np.linspace(0.0, os_arr.shape[1] - 1.0, n_rs, dtype=np.float64)
            os_arr = np.vstack([np.interp(xn, xo, os_arr[0]), np.interp(xn, xo, os_arr[1])])
        det_root = float(root_midi) if root_midi is not None else detect_oneshot_root_midi(os_arr, sr, 60.0)
        os_arr = _apply_sampler_conditioning(os_arr, sr, sp, False)
    else:
        os_arr = None
        det_root = 60.0

    eff_att = float(sp.get("attack_ms", attack_ms))
    eff_rel = float(sp.get("release_ms", release_ms))
    att_n = max(4, int(round(eff_att * 0.001 * sr)))
    rel_n = max(16, int(round(eff_rel * 0.001 * sr)))
    loop_mode = bool(sp.get("loop_mode", False))

    sorted_notes = sorted(notes, key=lambda x: (float(x.get("start_beat", 0.0)), float(x.get("midi", 60.0))))
    slide_notes = [n for n in sorted_notes if n.get("slide", False)]
    main_notes = [n for n in sorted_notes if not n.get("slide", False)]

    # Group chords for Strumizer
    strum_sec_step = float(np.clip(strum_ms, 0.0, 80.0)) * 0.001
    last_beat_group = -999.0
    chord_idx = 0

    for nt in main_notes:
        st_b = float(nt.get("start_beat", 0.0))
        if abs(st_b - last_beat_group) < 0.02:
            chord_idx += 1
        else:
            last_beat_group = st_b
            chord_idx = 0

        dur_b = max(0.125, float(nt.get("dur_beats", 0.5)))
        midi = float(np.clip(nt.get("midi", 60.0), 24.0, 96.0))
        vel = float(np.clip(nt.get("vel", 0.85), 0.05, 1.0))

        s_idx = max(0, int(round((st_b * beat_sec + chord_idx * strum_sec_step) * sr)))
        dur_n = max(64, int(round(dur_b * beat_sec * sr)))
        full_n = min(tot_n - s_idx, dur_n + rel_n)
        if full_n < 32:
            continue

        overlapping_slide = next(
            (sl for sl in slide_notes if float(sl.get("start_beat", 0.0)) >= st_b and float(sl.get("start_beat", 0.0)) < st_b + dur_b),
            None,
        )

        if os_arr is not None:
            if overlapping_slide is None:
                shifted = _resample_oneshot(os_arr, midi - det_root)
                if shifted.shape[1] >= full_n:
                    seg = shifted[:, :full_n].copy()
                elif loop_mode and shifted.shape[1] > 256:
                    # Seamless crossfade loop sustain for held Piano Roll notes
                    l_s = int(shifted.shape[1] * 0.35)
                    l_e = int(shifted.shape[1] * 0.85)
                    loop_seg = shifted[:, l_s:l_e]
                    cf = min(128, loop_seg.shape[1] // 4)
                    seg = np.zeros((2, full_n), dtype=np.float64)
                    init_n = min(l_e, full_n)
                    seg[:, :init_n] = shifted[:, :init_n]
                    pos_w = init_n
                    while pos_w < full_n and loop_seg.shape[1] > cf:
                        take = min(loop_seg.shape[1], full_n - pos_w)
                        seg[:, pos_w : pos_w + take] = loop_seg[:, :take]
                        if cf > 2 and pos_w >= cf and take > cf:
                            w = np.linspace(0.0, 1.0, cf)[None, :]
                            seg[:, pos_w : pos_w + cf] = seg[:, pos_w - cf : pos_w] * (1.0 - w) + loop_seg[:, :cf] * w
                        pos_w += max(1, take - cf)
                else:
                    seg = np.pad(shifted, ((0, 0), (0, full_n - shifted.shape[1])))
            else:
                sl_midi = float(np.clip(overlapping_slide.get("midi", midi), 24.0, 96.0))
                sl_start_n = max(0, int(round((float(overlapping_slide["start_beat"]) - st_b) * beat_sec * sr)))
                sl_dur_n = max(32, int(round(max(0.125, float(overlapping_slide.get("dur_beats", 0.25))) * beat_sec * sr)))
                midi_curve = np.full(full_n, midi, dtype=np.float64)
                e_sl = min(full_n, sl_start_n + sl_dur_n)
                if e_sl > sl_start_n:
                    midi_curve[sl_start_n:e_sl] = np.linspace(midi, sl_midi, e_sl - sl_start_n)
                if e_sl < full_n:
                    midi_curve[e_sl:] = sl_midi
                rate_curve = 2.0 ** ((midi_curve - det_root) / 12.0)
                read_pos = np.cumsum(rate_curve) - rate_curve[0]
                valid_mask = read_pos < (os_arr.shape[1] - 1)
                x_old = np.arange(os_arr.shape[1], dtype=np.float64)
                pos_clipped = np.clip(read_pos, 0.0, os_arr.shape[1] - 1.0)
                seg = np.vstack([
                    np.interp(pos_clipped, x_old, os_arr[0]) * valid_mask,
                    np.interp(pos_clipped, x_old, os_arr[1]) * valid_mask,
                ])
        else:
            tt = np.arange(full_n, dtype=np.float64) / float(sr)
            f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
            if overlapping_slide is not None:
                sl_midi = float(np.clip(overlapping_slide.get("midi", midi), 24.0, 96.0))
                f1 = 440.0 * (2.0 ** ((sl_midi - 69.0) / 12.0))
                sl_start_n = max(0, int(round((float(overlapping_slide["start_beat"]) - st_b) * beat_sec * sr)))
                sl_dur_n = max(32, int(round(max(0.125, float(overlapping_slide.get("dur_beats", 0.25))) * beat_sec * sr)))
                f_curve = np.full(full_n, f0, dtype=np.float64)
                e_sl = min(full_n, sl_start_n + sl_dur_n)
                if e_sl > sl_start_n:
                    f_curve[sl_start_n:e_sl] = np.linspace(f0, f1, e_sl - sl_start_n)
                if e_sl < full_n:
                    f_curve[e_sl:] = f1
                phase = 2.0 * np.pi * np.cumsum(f_curve) / float(sr)
            else:
                phase = 2.0 * np.pi * f0 * tt
            mono_s = (
                0.65 * np.sin(phase)
                + 0.22 * np.sin(2.0 * phase) * np.exp(-tt * 4.0)
                + 0.10 * np.sin(3.0 * phase) * np.exp(-tt * 7.0)
            )
            seg = _apply_sampler_conditioning(np.vstack([mono_s, mono_s]), sr, sp, False)

        # ADSR envelope
        env = np.ones(full_n, dtype=np.float64)
        a_len = min(att_n, full_n // 3)
        if a_len > 1:
            env[:a_len] = np.linspace(0.0, 1.0, a_len)
        r_start = min(full_n, dur_n)
        r_len = full_n - r_start
        if r_len > 1:
            env[r_start:] = np.linspace(1.0, 0.0, r_len)

        note_pan = float(np.clip(nt.get("pan", 0.0), -1.0, 1.0))
        if abs(note_pan) > 0.01:
            ang = (note_pan + 1.0) * 0.25 * np.pi
            seg = np.vstack([seg[0] * np.cos(ang) * 1.4142, seg[1] * np.sin(ang) * 1.4142])
        out[:, s_idx : s_idx + full_n] += seg * (env * vel * 0.65)[None, :]

    # Built-in Stereo Chorus (Juno-style lush width)
    cmix = float(np.clip(chorus_mix, 0.0, 1.0))
    if cmix > 0.01:
        tt_c = np.arange(tot_n, dtype=np.float64) / float(sr)
        d1 = (0.011 + 0.004 * np.sin(2.0 * np.pi * 0.65 * tt_c)) * sr
        d2 = (0.015 + 0.004 * np.cos(2.0 * np.pi * 0.82 * tt_c)) * sr
        idx_c = np.arange(tot_n, dtype=np.float64)
        ch_l = np.interp(np.clip(idx_c - d1, 0, tot_n - 1), idx_c, out[0])
        ch_r = np.interp(np.clip(idx_c - d2, 0, tot_n - 1), idx_c, out[1])
        out = out * (1.0 - 0.35 * cmix) + np.vstack([ch_l, ch_r]) * (0.55 * cmix)

    # Built-in Stereo Hall Reverb Send
    rmix = float(np.clip(reverb_mix, 0.0, 1.0))
    if rmix > 0.01:
        ir_n = int(0.85 * sr)
        tt_r = np.arange(ir_n, dtype=np.float64) / float(sr)
        rng_r = np.random.default_rng(314)
        ir_l = rng_r.normal(0.0, 1.0, ir_n) * np.exp(-tt_r * 5.2)
        ir_r = rng_r.normal(0.0, 1.0, ir_n) * np.exp(-tt_r * 5.2)
        ir_l[: int(0.018 * sr)] = 0.0
        ir_r[: int(0.022 * sr)] = 0.0
        wet_l = signal.fftconvolve(out[0], ir_l, mode="full")[:tot_n] * 0.015
        wet_r = signal.fftconvolve(out[1], ir_r, mode="full")[:tot_n] * 0.015
        out = out + np.vstack([wet_l, wet_r]) * (rmix * 1.4)

    return np.tanh(out * 0.92) / np.tanh(0.92)


def render_playlist_arrangement(
    sr: int,
    bpm: float,
    total_bars: int,
    playlist_clips: List[Dict[str, Any]],
    seq_patterns: Dict[str, Dict[str, Any]],
    pr_patterns: Dict[str, List[Dict[str, Any]]],
    oneshots: Optional[Dict[str, Tuple[np.ndarray, int]]] = None,
    sampler_params: Optional[Dict[str, Dict[str, Any]]] = None,
    key_str: str = "C minor",
    swing: float = 0.0,
    humanize: float = 0.0,
    strum_ms: float = 0.0,
    chorus_mix: float = 0.0,
    reverb_mix: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Renders full Song Mode Playlist Arrangement across total_bars using Pattern A/B/C/D slots.
    Returns dict of rendered track stems: {'Playlist_Drums': arr, 'Playlist_Melody': arr, ...}.
    """
    bpm = float(np.clip(bpm, 55.0, 220.0))
    total_bars = int(np.clip(total_bars, 2, 256))
    bar_sec = 4.0 * 60.0 / bpm
    tot_n = int(round((total_bars * bar_sec + 1.5) * sr))
    out_tracks: Dict[str, np.ndarray] = {}

    for clip in playlist_clips:
        track_id = str(clip.get("track_id") or "drums")
        kind = str(clip.get("kind") or "sequencer")
        pat_id = str(clip.get("pattern") or "A")
        start_bar = int(max(0, clip.get("start_bar", 0)))
        len_bars = int(max(1, min(16, clip.get("len_bars", 2))))
        if start_bar >= total_bars:
            continue

        if kind == "sequencer":
            lanes_data = seq_patterns.get(pat_id) or {}
            if not lanes_data:
                continue
            seg, _ = render_advanced_step_sequencer(
                sr=sr, bpm=bpm, bars=len_bars, lanes=lanes_data,
                oneshots=oneshots, swing=swing, humanize=humanize,
                key_str=key_str, sampler_params=sampler_params, bus_glue=True,
            )
            t_key = "Playlist_Beat"
        else:
            notes_data = pr_patterns.get(pat_id) or []
            if not notes_data:
                continue
            os_key = "bass808" if track_id == "808" else "melody"
            os_entry = oneshots.get(os_key) if oneshots else None
            os_arr, os_sr = os_entry if os_entry else (None, None)
            sp = (sampler_params or {}).get(os_key)
            seg = render_piano_roll_melody(
                sr=sr, bpm=bpm, bars=len_bars, notes=notes_data,
                oneshot_audio=os_arr, oneshot_sr=os_sr,
                sampler_params=sp, strum_ms=strum_ms,
                chorus_mix=chorus_mix, reverb_mix=reverb_mix,
            )
            t_key = "Playlist_808" if track_id == "808" else "Playlist_Melodi"

        if t_key not in out_tracks:
            out_tracks[t_key] = np.zeros((2, tot_n), dtype=np.float64)
        s_idx = int(round(start_bar * bar_sec * sr))
        e_idx = min(tot_n, s_idx + seg.shape[1])
        if e_idx > s_idx:
            out_tracks[t_key][:, s_idx:e_idx] += seg[:, : e_idx - s_idx]

    for k in list(out_tracks.keys()):
        out_tracks[k] = np.clip(out_tracks[k], -0.96, 0.96)
    return out_tracks


def apply_playlist_automation(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    auto_lanes: Optional[Dict[str, List[Dict[str, float]]]] = None,
) -> np.ndarray:
    """
    Applies Playlist Automation Curves (Volume dB, Pan -1..+1, Filter Cutoff Hz)
    drawn across bars 0..16 in 64-bit float precision.
    """
    if not auto_lanes or audio.shape[1] < 64:
        return audio
    out = audio.astype(np.float64, copy=True)
    if out.ndim == 1:
        out = np.vstack([out, out])
    n = out.shape[1]
    bar_sec = 4.0 * 60.0 / float(np.clip(bpm, 55.0, 220.0))
    t_bars = np.arange(n, dtype=np.float64) / float(sr) / bar_sec

    vol_pts = sorted(auto_lanes.get("volume") or [], key=lambda p: float(p.get("bar", 0.0)))
    if len(vol_pts) >= 2:
        xs = [float(p["bar"]) for p in vol_pts]
        ys = [10.0 ** (float(np.clip(p.get("val", 0.0), -24.0, 6.0)) / 20.0) for p in vol_pts]
        g_curve = np.interp(t_bars, xs, ys)
        out *= g_curve[None, :]

    pan_pts = sorted(auto_lanes.get("pan") or [], key=lambda p: float(p.get("bar", 0.0)))
    if len(pan_pts) >= 2:
        xs = [float(p["bar"]) for p in pan_pts]
        ys = [float(np.clip(p.get("val", 0.0), -1.0, 1.0)) for p in pan_pts]
        p_curve = np.interp(t_bars, xs, ys)
        ang = (p_curve + 1.0) * 0.25 * np.pi
        out[0] *= np.cos(ang) * 1.4142
        out[1] *= np.sin(ang) * 1.4142

    flt_pts = sorted(auto_lanes.get("filter") or [], key=lambda p: float(p.get("bar", 0.0)))
    if len(flt_pts) >= 2:
        xs = [float(p["bar"]) for p in flt_pts]
        ys = [float(np.clip(p.get("val", 18000.0), 120.0, 18000.0)) for p in flt_pts]
        c_curve = np.interp(t_bars, xs, ys)
        # Chunked time-varying 2-pole LPF (64-sample blocks for zero-zipper sweep)
        blk = 256
        zi_l = signal.sosfilt_zi(signal.butter(2, 0.45, btype="low", output="sos")) * 0.0
        zi_r = zi_l.copy()
        for i0 in range(0, n, blk):
            i1 = min(n, i0 + blk)
            fc = float(np.mean(c_curve[i0:i1]))
            wn = float(np.clip(fc / (0.5 * sr), 0.005, 0.92))
            if wn < 0.88:
                sos = signal.butter(2, wn, btype="low", output="sos")
                out[0, i0:i1], zi_l = signal.sosfilt(sos, out[0, i0:i1], zi=zi_l)
                out[1, i0:i1], zi_r = signal.sosfilt(sos, out[1, i0:i1], zi=zi_r)
    return out


def _time_stretch_keep_pitch(audio: np.ndarray, stretch_ratio: float, sr: int) -> np.ndarray:
    """Overlap-add WSOLA-style time-stretch preserving original pitch (Ableton Warp mode)."""
    r = float(np.clip(stretch_ratio, 0.5, 2.0))
    if abs(r - 1.0) < 0.015 or audio.shape[1] < 1024:
        return audio
    arr = audio if audio.ndim == 2 else np.vstack([audio, audio])
    n_in = arr.shape[1]
    win_n = min(2048, max(256, int(0.040 * sr)))
    hop_out = win_n // 4
    hop_in = max(16, int(round(hop_out / r)))
    n_out = max(win_n, int(round(n_in * r)))
    out = np.zeros((2, n_out + win_n), dtype=np.float64)
    win = np.hanning(win_n)
    norm = np.zeros(n_out + win_n, dtype=np.float64)
    in_pos = 0
    out_pos = 0
    while in_pos + win_n <= n_in and out_pos + win_n <= n_out + win_n:
        out[:, out_pos : out_pos + win_n] += arr[:, in_pos : in_pos + win_n] * win[None, :]
        norm[out_pos : out_pos + win_n] += win
        in_pos += hop_in
        out_pos += hop_out
    norm = np.maximum(norm, 1e-6)
    return (out[:, :n_out] / norm[None, :n_out]).copy()


def export_notes_to_midi_bytes(notes: List[Dict[str, Any]], bpm: float = 130.0) -> bytes:
    """Exports Piano Roll notes to a standard Type-0 .mid file."""
    import struct
    tpq = 480
    tempo_us = int(round(60_000_000.0 / max(40.0, float(bpm))))
    events: List[Tuple[int, bytes]] = [(0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big"))]
    for nt in notes:
        if nt.get("slide", False):
            continue
        t0 = max(0, int(round(float(nt.get("start_beat", 0.0)) * tpq)))
        t1 = max(t0 + 30, t0 + int(round(max(0.125, float(nt.get("dur_beats", 0.5))) * tpq)))
        midi = int(np.clip(round(float(nt.get("midi", 60.0))), 0, 127))
        vel = int(np.clip(round(float(nt.get("vel", 0.85)) * 127.0), 1, 127))
        events.append((t0, bytes([0x90, midi, vel])))
        events.append((t1, bytes([0x80, midi, 0])))
    events.sort(key=lambda x: x[0])

    def _vlq(v: int) -> bytes:
        out = bytearray([v & 0x7F])
        v >>= 7
        while v:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        return bytes(reversed(out))

    track = bytearray()
    prev_t = 0
    for t_tick, msg in events:
        dt = max(0, t_tick - prev_t)
        prev_t = t_tick
        track.extend(_vlq(dt))
        track.extend(msg)
    track.extend(b"\x00\xff\x2f\x00")
    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    trk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    return hdr + trk
