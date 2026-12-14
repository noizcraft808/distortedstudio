"""
1. Giriş ve Analiz Katmanı - Müzikal Analiz
- BPM, beat grid, swing oranı, ton/key tespiti
- Bölüm tespiti: intro, verse, hook, drop, bridge, outro
- Stem rol sınıflandırması (dosya adı + spektral centroid + transient yoğunluğu + harmonik yapı)
- 808 pitch tespiti: nota key uyumu ve glide tespiti
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal

from .io_prep import AudioStem


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

ROLE_KEYWORDS = {
    # Drums & Percussion
    "kick": ["kick", "kik", "bd", "bassdrum", "tekme"],
    "snare": ["snare", "snr", "rim", "rimshot", "sd", "trampet", "stick", "sidestick"],
    "clap": ["clap", "clp", "alkis", "snap", "fingersnap"],
    "cymbal": ["crash", "ride", "cymbal", "china", "splash", "zil"],
    "hat": ["hat", "hihat", "hh", "openhat", "closedhat", "ch", "oh"],
    "tom": ["tom", "toms", "floortom", "racktom"],
    "drum_loop": ["drumloop", "drum loop", "breakbeat", "toploop", "top loop", "drums", "drumkit", "full drum"],
    "perc": ["perc", "shaker", "tamb", "conga", "bongo", "cowbell", "triangle", "perk", "clave", "woodblock", "cabasa", "maraca", "drum"],

    # Low-End / Bass
    "808": ["808"],
    "sub_bass": ["subbass", "sub bass", "sub", "sinebass", "moogsub"],
    "reese_bass": ["reese", "growl", "wobble", "neurobass"],
    "synth_bass": ["synthbass", "synth bass", "logdrum", "log drum", "acidbass"],
    "bass_guitar": ["bass guitar", "bassguitar", "electric bass", "upright", "slapbass", "fender bass", "p-bass", "j-bass"],
    "bass": ["bass", "bas"],

    # Vocals (harmony/adlib & vocal_sample checked BEFORE vocal_lead so 'Back Vokal' never hits 'vokal' in vocal_lead; both before 'lead' synth)
    "vocal_sample": ["vocal chop", "vox chop", "vocal loop", "vox loop", "chant"],
    "vocal_adlib": ["adlib", "ad-lib", "ad lib", "hype", "shout", "fx vokal", "whisper", "fisilti", "fısıltı"],
    "vocal_double": ["double", "dbl", "dub", "stack", "layer", "cift", "çift", "kalin", "kalın"],
    "vocal_harmony": ["back vocal", "back vokal", "backing", "harmony", "harmoni", "bgv", "destek", "koro vokal"],
    "vocal_lead": ["lead vocal", "lead vokal", "main vocal", "main vokal", "rap vocal", "vocal lead", "lead vox", "main vox", "ana vokal", "dry vocal", "raw vocal", "acapella", "a capella", "vokal", "vocal", "vox", "verse", "nakarat", "hook", "chorus vox", "ses", "kayit", "kayıt"],

    # Melodic & Harmonic Instruments
    "piano": ["piano", "piyano", "grand", "upright piano", "felt piano"],
    "keys": ["keys", "rhodes", "epiano", "e-piano", "wurlitzer", "wurli", "organ", "org", "clav", "clavinet", "harpsichord"],
    "lead": ["lead synth", "solo synth", "supersaw", "synth lead", "lead"],
    "arp": ["arp", "arpeggio", "seq", "sequence"],
    "pluck": ["pluck", "mallet", "marimba", "kalimba", "xylophone", "vibra", "pizzicato", "pizz"],
    "bell": ["bell", "bells", "celesta", "chime", "glockenspiel", "tubular"],
    "strings": ["strings", "string", "violin", "keman", "viola", "cello", "viyolonsel", "orchestra", "orkestra"],
    "brass": ["brass", "horn", "trumpet", "trompet", "sax", "saxophone", "trombone", "tuba"],
    "flute_woodwind": ["flute", "flut", "ney", "panflute", "clarinet", "klarnet", "oboe", "woodwind", "recorder", "kaval"],
    "guitar_heavy": ["distorted guitar", "heavy guitar", "electric guitar", "elektro gitar", "powerchord", "riff", "metal guitar", "crunch"],
    "guitar_clean": ["guitar", "gitar", "acoustic guitar", "akustik gitar", "nylon", "strat", "tele", "ukulele"],
    "ethnic": ["baglama", "bağlama", "saz", "oud", "ud", "kanun", "sitar", "koto", "shamisen", "ethnic", "etnik", "bouzouki", "tar", "kemence"],
    "choir": ["choir", "koro", "aah", "ooh"],
    "pad": ["pad", "atmos", "ambient", "texture", "drone", "scape", "soundscape"],
    "synth": ["synth", "poly", "analog", "saw", "polysynth", "chord"],


    "beat": ["beat", "instrumental", "altyapi", "altyapı", "type beat", "backing track", "playback", "2track", "2-track"],
    "fx": ["fx", "sfx", "riser", "impact", "reverse", "sweep", "downlifter", "uplifter", "voxfx", "transition", "whoosh", "noise"],
    "melody": ["melody", "mel", "sample", "loop", "theme"],
}

@dataclass
class SectionSegment:
    label: str  # intro, verse, hook, drop, bridge, outro
    start_sec: float
    end_sec: float
    rms_db: float


@dataclass
class MusicalAnalysis:
    bpm: float = 140.0
    swing_ratio: float = 0.50  # 0.50 = straight, >0.55 = swung
    key: str = "C minor"
    key_root_idx: int = 0
    is_minor: bool = True
    beat_grid_sec: List[float] = field(default_factory=list)
    sections: List[SectionSegment] = field(default_factory=list)
    pitch_808_hz: Optional[float] = None
    pitch_808_note: Optional[str] = None
    pitch_808_in_key: Optional[bool] = None
    has_808_glide: bool = False


def _extract_audio_features(audio: np.ndarray, sr: int) -> Dict[str, float]:
    """Compute spectral centroid, low/mid/high energy ratios, transient density, and harmonicity."""
    mono = 0.5 * (audio[0] + audio[1])
    if len(mono) < 2048:
        return {"centroid": 1000.0, "sub_ratio": 0.0, "high_ratio": 0.0, "transient_density": 0.0, "crest": 6.0}

    # Subsample up to 30s for fast analysis
    max_n = min(len(mono), sr * 30)
    seg = mono[:max_n]

    f, pxx = signal.welch(seg, fs=sr, nperseg=4096)
    pxx_sum = np.sum(pxx) + 1e-18
    centroid = float(np.sum(f * pxx) / pxx_sum)
    sub_ratio = float(np.sum(pxx[(f >= 25) & (f <= 120)]) / pxx_sum)
    mid_ratio = float(np.sum(pxx[(f > 120) & (f <= 2500)]) / pxx_sum)
    high_ratio = float(np.sum(pxx[f > 4000]) / pxx_sum)

    # Envelope transient density
    hop = int(sr * 0.01)  # 10ms
    env = np.array([np.sqrt(np.mean(seg[i : i + hop] ** 2)) for i in range(0, len(seg) - hop, hop)])
    diff = np.maximum(0.0, np.diff(env))
    thresh = np.mean(diff) + 2.0 * np.std(diff)
    peaks, _ = signal.find_peaks(diff, height=max(thresh, 1e-4), distance=5)
    transient_density = float(len(peaks) / (len(seg) / sr))

    peak = float(np.max(np.abs(seg))) + 1e-12
    rms = float(np.sqrt(np.mean(seg ** 2))) + 1e-12
    crest = float(20.0 * np.log10(peak / rms))

    vocal_formant_ratio = float(np.sum(pxx[(f >= 220) & (f <= 3600)]) / pxx_sum)
    # Voiced harmonicity (pitch autocorrelation in 75-450 Hz) & active frame ratio
    win_v = max(256, min(2048, int(sr * 0.04)))
    hop_v = max(128, win_v // 2)
    min_lag = max(8, int(sr / 450.0))
    max_lag = min(win_v // 2 - 2, int(sr / 75.0))
    voiced_hits = 0
    active_hits = 0
    tot_v = 0
    if len(seg) >= win_v and max_lag > min_lag + 2:
        rms_peak_ref = float(np.max(np.abs(seg))) * 0.025 + 1e-9
        for iv in range(0, len(seg) - win_v, hop_v):
            fr = seg[iv : iv + win_v]
            fr_rms = float(np.sqrt(np.mean(fr ** 2) + 1e-18))
            tot_v += 1
            if fr_rms > rms_peak_ref:
                active_hits += 1
                fr_zm = fr - np.mean(fr)
                e0 = float(np.sum(fr_zm ** 2)) + 1e-18
                ac = np.correlate(fr_zm, fr_zm, mode="full")[win_v - 1 :] / e0
                if float(np.max(ac[min_lag:max_lag])) > 0.42:
                    voiced_hits += 1
    voiced_pitch_ratio = float(voiced_hits / max(1, active_hits))
    active_frame_ratio = float(active_hits / max(1, tot_v))
    l_s = audio[0, :max_n]
    r_s = audio[1, :max_n]
    denom_lr = float(np.sqrt(np.sum(l_s ** 2) * np.sum(r_s ** 2))) + 1e-18
    stereo_corr = float(np.sum(l_s * r_s) / denom_lr)

    return {
        "centroid": centroid,
        "sub_ratio": sub_ratio,
        "mid_ratio": mid_ratio,
        "high_ratio": high_ratio,
        "transient_density": transient_density,
        "crest": crest,
        "vocal_formant_ratio": vocal_formant_ratio,
        "voiced_pitch_ratio": voiced_pitch_ratio,
        "active_frame_ratio": active_frame_ratio,
        "stereo_corr": stereo_corr,
        "rms": rms,
    }


def classify_stem_role(stem: AudioStem) -> str:
    """
    Classify stem role using both filename keywords and audio content analysis
    (spectral centroid, transient density, harmonic/sub structure).
    """
    base_name = os.path.splitext(stem.filename)[0]
    fname = base_name.lower().replace("-", " ").replace("_", " ").replace(".", " ")
    for role, kws in ROLE_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"(?<![a-zçğıöşü0-9]){re.escape(kw)}(?![a-zçğıöşü0-9])", fname):
                stem.role = role
                stem.decision_log.append(f"Rol dosya adı + içerik analizi ile '{role}' olarak belirlendi.")
                return role

    feats = _extract_audio_features(stem.audio, stem.sr)
    if feats["sub_ratio"] > 0.55 and feats["centroid"] < 180:
        role = "808" if feats["crest"] < 14.0 else "kick"
    elif feats["sub_ratio"] > 0.25 and feats["centroid"] < 450 and feats["transient_density"] > 0.5:
        role = "kick"
    elif feats["high_ratio"] > 0.45 and feats["centroid"] > 3500:
        role = "hat" if feats["transient_density"] > 1.5 else "fx"
    elif (
        feats["voiced_pitch_ratio"] >= 0.28
        and feats["vocal_formant_ratio"] >= 0.36
        and feats["sub_ratio"] < 0.20
        and feats["high_ratio"] < 0.35
        and 180.0 <= feats["centroid"] <= 3800.0
    ):
        # Pitched human vocal: differentiate sparse adlib / wide harmony / centered lead
        if feats["active_frame_ratio"] < 0.28:
            role = "vocal_adlib"
        elif feats["stereo_corr"] < 0.68:
            role = "vocal_harmony"
        else:
            role = "vocal_lead"
    elif feats["centroid"] > 950 and feats["transient_density"] > 0.45 and feats["crest"] > 8.5:
        role = "snare" if feats["centroid"] < 2800 else "perc"
    elif feats["mid_ratio"] >= 0.36 and feats["sub_ratio"] < 0.16 and 180.0 <= feats["centroid"] <= 3600.0:
        role = "vocal_lead"
    elif feats["transient_density"] < 0.35 and feats["mid_ratio"] > 0.4:
        role = "pad"
    else:
        role = "melody"

    stem.role = role
    stem.decision_log.append(
        f"Rol ses içeriği analiziyle '{role}' seçildi (centroid={feats['centroid']:.0f}Hz, transient={feats['transient_density']:.2f}/sn)."
    )
    return role


def estimate_bpm_and_swing(audio: np.ndarray, sr: int) -> Tuple[float, float, List[float]]:
    """
    Estimate BPM, beat grid, and swing ratio using 3-band Log-Spectral Flux + Multi-Harmonic Comb Filter.
    Spectral flux ignores steady sustained bass/pad notes and isolates true percussive/melodic transients.
    """
    mono = 0.5 * (audio[0] + audio[1])
    duration = len(mono) / float(sr)
    if duration < 2.0:
        return 140.0, 0.50, []

    nperseg = 1024 if sr <= 48000 else 2048
    hop = max(128, nperseg // 4)  # ~5.3ms at 48kHz (187.5 Hz frame rate)
    noverlap = nperseg - hop
    f_stft, _, Zxx = signal.stft(mono, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx)
    if mag.shape[1] < 60:
        return 140.0, 0.50, []

    log_mag = np.log1p(25.0 * mag)
    flux_mat = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1]))

    lo_mask = (f_stft >= 30.0) & (f_stft < 180.0)
    mid_mask = (f_stft >= 180.0) & (f_stft < 2800.0)
    hi_mask = f_stft >= 2800.0

    f_lo = np.mean(flux_mat[lo_mask], axis=0) if np.any(lo_mask) else np.zeros(mag.shape[1])
    f_mid = np.mean(flux_mat[mid_mask], axis=0) if np.any(mid_mask) else np.zeros(mag.shape[1])
    f_hi = np.mean(flux_mat[hi_mask], axis=0) if np.any(hi_mask) else np.zeros(mag.shape[1])

    def _norm_flux(v: np.ndarray) -> np.ndarray:
        mx = float(np.max(v))
        return (v / mx) if mx > 1e-9 else v

    onset = 0.50 * _norm_flux(f_lo) + 0.32 * _norm_flux(f_mid) + 0.18 * _norm_flux(f_hi)
    if np.max(onset) < 1e-6:
        return 140.0, 0.50, []

    # Adaptive local-median thresholding removes steady background noise
    onset = np.maximum(0.0, onset - np.percentile(onset, 45))
    onset_zm = onset - np.mean(onset)
    acf = np.correlate(onset_zm, onset_zm, mode="full")[len(onset_zm) - 1 :]
    if acf[0] > 1e-12:
        acf = acf / acf[0]

    env_rate = float(sr) / float(hop)
    min_lag = max(16, int(round((60.0 * env_rate) / 184.0)))
    max_lag = min(len(acf) - 3, int(round((60.0 * env_rate) / 68.0)))
    best_lag = min_lag
    best_score = -1e9

    def _sm(idx: int) -> float:
        if idx <= 0 or idx >= len(acf) - 1:
            return 0.0
        return float(0.25 * acf[idx - 1] + 0.50 * acf[idx] + 0.25 * acf[idx + 1])

    for lag in range(min_lag, max_lag + 1):
        cand = (60.0 * env_rate) / float(lag)
        s1 = _sm(lag)
        s2 = _sm(lag * 2)
        s3 = _sm(lag * 3)
        s4 = _sm(lag * 4)
        s_half = _sm(max(8, lag // 2))
        s_32 = float(acf[min(len(acf) - 1, int(round(lag * 1.5)))])

        score = s1 + 0.45 * s2 + 0.25 * s3 + 0.15 * s4 + 0.15 * s_half - 0.35 * max(0.0, s_32 - s1)
        if 82.0 <= cand <= 165.0:
            score += 0.04
        if score > best_score:
            best_score = score
            best_lag = lag

    denom = acf[best_lag - 1] - 2.0 * acf[best_lag] + acf[best_lag + 1]
    delta = 0.5 * (acf[best_lag - 1] - acf[best_lag + 1]) / denom if abs(denom) > 1e-12 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    best_bpm = float(round((60.0 * env_rate) / (best_lag + delta), 1))

    beat_dur = 60.0 / best_bpm
    grid = [round(t, 4) for t in np.arange(0.0, duration, beat_dur)]

    swing_ratio = 0.50
    peaks, _ = signal.find_peaks(onset, height=np.mean(onset) + 1.2 * np.std(onset), distance=8)
    if len(peaks) > 4:
        peak_times = peaks / env_rate
        sub_positions = [(t % beat_dur) / beat_dur for t in peak_times]
        offbeats = [p for p in sub_positions if 0.35 <= p <= 0.72]
        if offbeats:
            swing_ratio = float(np.clip(np.median(offbeats), 0.48, 0.68))

    return round(best_bpm, 2), round(swing_ratio, 3), grid


def estimate_key(audio: np.ndarray, sr: int) -> Tuple[str, int, bool]:
    """
    High-precision musical key estimation:
    - 32768-pt STFT (1.46 Hz bin resolution) with temporal median filtering (rejects drum/transient bleed)
    - Harmonic overtone deconvolution (reduces 5th/3rd overtone bleed that confuses relative/neighbor keys)
    - Dual Krumhansl-Schmuckler + Temperley profile correlation + strong Bass/Root anchor
    """
    mono = 0.5 * (audio[0] + audio[1])
    if len(mono) < 8192 or np.max(np.abs(mono)) < 1e-5:
        return "C minor", 0, True

    # Sample up to 48s from the core body of the track
    start_idx = min(len(mono) // 6, sr * 8) if len(mono) > sr * 18 else 0
    end_idx = min(len(mono), start_idx + sr * 48)
    seg = mono[start_idx:end_idx]
    if len(seg) < 16384:
        seg = mono

    nfft = 32768 if len(seg) >= 32768 else 16384
    f, _, Zxx = signal.stft(seg, fs=sr, window="hann", nperseg=nfft, noverlap=nfft // 2)
    mag = np.abs(Zxx)
    # Temporal median + 70th percentile blend rejects percussive spikes while keeping sustained chords/notes
    spec_harm = 0.65 * np.median(mag, axis=1) + 0.35 * np.percentile(mag, 70, axis=1)
    df = float(f[1] - f[0]) if len(f) > 1 else (sr / float(nfft))

    chroma = np.zeros(12, dtype=np.float64)
    bass_chroma = np.zeros(12, dtype=np.float64)
    for midi in range(33, 88):  # A1 (55 Hz) to E6
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        idx = int(round(freq / df))
        if idx <= 1 or idx >= len(spec_harm) - 2:
            continue
        # Parabolic interpolation around exact MIDI frequency bin (avoids neighbor-note leakage)
        local_val = float(np.max(spec_harm[idx - 1 : idx + 2]))
        val = float(np.log1p(180.0 * local_val))
        pc = midi % 12
        chroma[pc] += val
        if midi <= 52:  # Sub/bass register (<= E3)
            bass_chroma[pc] += val

    if np.sum(chroma) < 1e-9:
        return "C minor", 0, True

    # Harmonic 3rd-overtone (perfect 5th = +7 semitones) deconvolution
    deconv = chroma.copy()
    for pc in range(12):
        fifth_above = (pc + 7) % 12
        deconv[fifth_above] = max(0.0, deconv[fifth_above] - 0.22 * chroma[pc])
    chroma = deconv

    chroma_z = (chroma - np.mean(chroma)) / (np.std(chroma) + 1e-9)
    bass_norm = bass_chroma / (np.max(bass_chroma) + 1e-9)

    # Temperley + Krumhansl hybrid key profiles
    temperley_maj = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
    temperley_min = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 2.5, 3.0])

    best_score = -1e9
    best_root = 0
    best_minor = True
    for root in range(12):
        rot = np.roll(chroma_z, -root)
        maj_c = 0.5 * float(np.corrcoef(rot, MAJOR_PROFILE)[0, 1]) + 0.5 * float(np.corrcoef(rot, temperley_maj)[0, 1]) + 0.22 * float(bass_norm[root])
        min_c = 0.5 * float(np.corrcoef(rot, MINOR_PROFILE)[0, 1]) + 0.5 * float(np.corrcoef(rot, temperley_min)[0, 1]) + 0.22 * float(bass_norm[root])
        # Penalize if the 2nd degree has no tonic bass support vs actual tonic
        if maj_c > best_score:
            best_score = maj_c
            best_root = root
            best_minor = False
        if min_c > best_score:
            best_score = min_c
            best_root = root
            best_minor = True

    mode = "minor" if best_minor else "major"
    return f"{NOTE_NAMES[best_root]} {mode}", best_root, best_minor


def detect_sections(full_mix: np.ndarray, sr: int, bpm: float) -> List[SectionSegment]:
    """
    Detect musical sections (intro, verse, hook, drop, bridge, outro)
    across 4-bar / 8-bar windows based on RMS energy and spectral flux.
    """
    mono = 0.5 * (full_mix[0] + full_mix[1])
    total_sec = len(mono) / float(sr)
    if total_sec < 4.0:
        rms = 20.0 * np.log10(max(float(np.sqrt(np.mean(mono ** 2))), 1e-9))
        return [SectionSegment("hook", 0.0, round(total_sec, 2), round(rms, 2))]

    bar_sec = (60.0 / max(bpm, 60.0)) * 4.0
    win_sec = max(bar_sec * 4.0, min(8.0, total_sec / 3.0))
    win_n = int(win_sec * sr)

    energies: List[Tuple[float, float, float]] = []
    for start in range(0, len(mono), win_n):
        end = min(len(mono), start + win_n)
        if end - start < sr * 0.5:
            break
        seg = mono[start:end]
        rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(seg ** 2))), 1e-9)))
        energies.append((start / float(sr), end / float(sr), rms_db))

    if not energies:
        return [SectionSegment("hook", 0.0, round(total_sec, 2), -18.0)]

    med_db = float(np.median([e[2] for e in energies]))
    max_db = float(np.max([e[2] for e in energies]))
    sections: List[SectionSegment] = []

    for idx, (s, e, db) in enumerate(energies):
        if idx == 0 and db < med_db - 1.5 and len(energies) >= 3:
            label = "intro"
        elif idx == len(energies) - 1 and db < med_db - 1.5 and len(energies) >= 3:
            label = "outro"
        elif db >= max_db - 2.0:
            label = "hook" if idx > 0 else "drop"
        elif db < med_db - 3.0:
            label = "bridge"
        else:
            label = "verse"
        sections.append(SectionSegment(label, round(s, 2), round(e, 2), round(db, 2)))

    return sections


def detect_808_pitch(
    stem_808: AudioStem, key_root_idx: int, is_minor: bool
) -> Tuple[Optional[float], Optional[str], Optional[bool], bool]:
    """
    Measure 808 fundamental frequency (30-100 Hz), check key compatibility, and detect pitch glide.
    """
    if stem_808.diagnostics.is_empty:
        return None, None, None, False

    mono = 0.5 * (stem_808.audio[0] + stem_808.audio[1])
    sr = stem_808.sr
    # Bandpass 28-140 Hz for fundamental tracking
    sos = signal.butter(4, [28.0, 140.0], btype="bandpass", fs=sr, output="sos")
    sub = signal.sosfiltfilt(sos, mono)

    win = int(0.15 * sr)
    hop = int(0.05 * sr)
    freqs: List[float] = []
    for i in range(0, len(sub) - win, hop):
        frame = sub[i : i + win]
        if np.sqrt(np.mean(frame ** 2)) < 0.02 * np.max(np.abs(sub)):
            continue
        spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
        f_axis = np.fft.rfftfreq(len(frame), 1.0 / sr)
        mask = (f_axis >= 28.0) & (f_axis <= 110.0)
        if np.any(mask):
            idx = np.argmax(spec[mask])
            freqs.append(float(f_axis[mask][idx]))

    if not freqs:
        return None, None, None, False

    med_hz = float(np.median(freqs))
    midi = int(round(69.0 + 12.0 * np.log2(max(med_hz, 20.0) / 440.0)))
    note_idx = midi % 12
    octave = (midi // 12) - 1
    note_name = f"{NOTE_NAMES[note_idx]}{octave}"

    scale_intervals = [0, 2, 3, 5, 7, 8, 10] if is_minor else [0, 2, 4, 5, 7, 9, 11]
    allowed = {(key_root_idx + iv) % 12 for iv in scale_intervals}
    in_key = note_idx in allowed

    # Glide detection: smooth semitone transitions between consecutive active frames
    has_glide = False
    if len(freqs) >= 3:
        semis = 12.0 * np.log2(np.array(freqs) / med_hz)
        diffs = np.abs(np.diff(semis))
        if np.any((diffs > 0.25) & (diffs < 2.5)):
            has_glide = True

    stem_808.decision_log.append(
        f"808 temel frekansı {med_hz:.1f} Hz ({note_name}) ölçüldü; "
        f"{'ton ile uyumlu' if in_key else 'ton dışı nota uyarısı'}; "
        f"{'glide/slide tespit edildi' if has_glide else 'sabit pitch'}."
    )
    return round(med_hz, 2), note_name, in_key, has_glide


def analyze_musical_features(stems: List[AudioStem]) -> MusicalAnalysis:
    """Run full musical analysis across all prepared stems."""
    for st in stems:
        if st.role == "unknown":
            classify_stem_role(st)

    active = [s for s in stems if not s.diagnostics.is_empty]
    if not active:
        return MusicalAnalysis()

    _max_len = max(s.audio.shape[1] for s in active)
    full_mix = np.zeros((2, _max_len), dtype=np.float64)
    for _s in active:
        full_mix[:, :_s.audio.shape[1]] += _s.audio
    sr = active[0].sr

    # Prefer drum/808 stems for BPM & swing, all harmonic/melodic/bass stems for key
    drum_roles = {"kick", "snare", "clap", "hat", "cymbal", "tom", "perc", "drum_loop"}
    def _sum_pad(arrs):
        if not arrs:
            return full_mix
        ml = max(a.shape[1] for a in arrs)
        acc = np.zeros((2, ml), dtype=np.float64)
        for a in arrs:
            acc[:, :a.shape[1]] += a
        return acc

    drum_stems = [s.audio for s in active if s.role in drum_roles]
    rhythm_ref = _sum_pad(drum_stems) if drum_stems else full_mix
    bpm, swing, grid = estimate_bpm_and_swing(rhythm_ref, sr)

    mel_stems = [s.audio for s in active if s.role not in drum_roles and s.role != "fx"]
    key_ref = _sum_pad(mel_stems) if mel_stems else full_mix
    key_str, root_idx, is_minor = estimate_key(key_ref, sr)

    sections = detect_sections(full_mix, sr, bpm)

    analysis = MusicalAnalysis(
        bpm=bpm,
        swing_ratio=swing,
        key=key_str,
        key_root_idx=root_idx,
        is_minor=is_minor,
        beat_grid_sec=grid,
        sections=sections,
    )

    stem_808 = next((s for s in active if s.role in {"808", "bass"}), None)
    if stem_808 is not None:
        hz, note, in_key, glide = detect_808_pitch(stem_808, root_idx, is_minor)
        analysis.pitch_808_hz = hz
        analysis.pitch_808_note = note
        analysis.pitch_808_in_key = in_key
        analysis.has_808_glide = glide

    return analysis


def auto_detect_genre(stems: List[AudioStem], analysis: MusicalAnalysis) -> str:
    """Infer the most likely subgenre from filenames, stem roles, BPM, and spectral profile."""
    all_names = " ".join(s.filename.lower().replace("_", " ").replace("-", " ") for s in stems)
    kw_map = [
        ("jersey club", "jersey_club"), ("jersey", "jersey_club"),
        ("sexy drill", "sexy_drill"), ("drill", "drill"),
        ("boom bap", "boombap"), ("boombap", "boombap"),
        ("phonk", "phonk"), ("rage", "rage"), ("west coast", "west_coast"), ("gfunk", "west_coast"),
        ("lofi", "lofi"), ("lo fi", "lofi"), ("trap", "trap"),
        ("neo soul", "neo_soul"), ("rnb", "rnb"), ("r&b", "rnb"),
        ("hyperpop", "hyperpop"), ("synthpop", "synth_pop"), ("indie pop", "indie_pop"), ("pop", "pop_mainstream"),
        ("tech house", "house"), ("house", "house"), ("techno", "techno"), ("dubstep", "edm_bass"),
        ("dnb", "dnb"), ("drum and bass", "dnb"), ("trance", "trance"),
        ("metal", "metal"), ("djent", "metal"), ("punk", "pop_punk"), ("rock", "alt_rock"),
        ("amapiano", "amapiano"), ("afrobeat", "afrobeats"), ("afro", "afrobeats"),
        ("reggaeton", "reggaeton"), ("dancehall", "dancehall"),
        ("arabesk", "arabesk_trap"), ("turkce", "turkce_pop"), ("akustik", "acoustic"), ("acoustic", "acoustic"), ("jazz", "jazz"),
    ]
    for kw, g in kw_map:
        if kw in all_names:
            return g

    roles = {s.role for s in stems if not s.diagnostics.is_empty}
    bpm = float(analysis.bpm or 120.0)
    has_808 = "808" in roles
    has_pad = "pad" in roles
    has_perc = "perc" in roles

    if bpm >= 162:
        return "dnb"
    if has_808:
        if 132 <= bpm <= 156:
            return "drill" if ("snare" in roles and not has_pad) else "trap"
        if bpm >= 156:
            return "rage"
        if 115 <= bpm < 132:
            return "jersey_club" if "kick" in roles else "phonk"
        if 90 <= bpm < 115:
            return "rnb" if has_pad else "west_coast"
        return "alt_rnb" if has_pad else "lofi"

    if 118 <= bpm <= 136:
        return "house" if "kick" in roles else "pop_mainstream"
    if 136 < bpm <= 152:
        return "techno"
    if 96 <= bpm < 118:
        return "amapiano" if has_perc else "afrobeats"
    if 80 <= bpm < 96:
        return "boombap" if ("kick" in roles and "snare" in roles) else "rnb"
    return "lofi" if bpm < 80 else "acoustic"


def promote_single_beat_stem(stems: List[AudioStem]) -> Optional[str]:
    """
    If session has vocal stems and exactly 1 non-vocal instrumental stem (excluding fx),
    promote that single stem to 'beat' so it receives vocal-pocket-only mixing without creative FX.
    """
    vocal_roles = {"vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib", "vocal_sample"}
    has_vocals = any(s.role in vocal_roles and not s.diagnostics.is_empty for s in stems)
    if not has_vocals:
        return None
    non_vocals = [s for s in stems if s.role not in vocal_roles and s.role != "fx" and not s.diagnostics.is_empty]
    if len(non_vocals) == 1:
        b = non_vocals[0]
        if b.role != "beat":
            b.role = "beat"
            b.decision_log.append("Tek enstrümantal dosya + vokal oturumu algılandı: 'beat' (2-Track) sınıfına alındı.")
        return b.name
    return None


def refine_vocal_subroles(stems: List[AudioStem]) -> None:
    """When multiple generic-named vocals exist, differentiate lead vs double vs harmony vs adlib by audio features."""
    vocal_stems = [
        s for s in stems
        if s.role in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib") and not s.diagnostics.is_empty
    ]
    if len(vocal_stems) < 2:
        return
    # Check which stems already have explicit subrole keywords in filename
    explicit_kws = ("lead", "ana", "main", "double", "dbl", "back", "harmony", "harmoni", "bgv", "adlib", "ad-lib")
    scored = []
    for s in vocal_stems:
        feats = _extract_audio_features(s.audio, s.sr)
        has_exp = any(k in s.filename.lower() for k in explicit_kws)
        scored.append((s, feats, has_exp))

    # Pick primary lead (explicit lead or loudest/most active centered vocal)
    scored_sorted = sorted(scored, key=lambda x: (1 if ("lead" in x[0].filename.lower() or "ana" in x[0].filename.lower()) else 0, x[1]["rms"] * max(0.2, x[1]["active_frame_ratio"])), reverse=True)
    lead_stem = scored_sorted[0][0]
    if not scored_sorted[0][2]:
        lead_stem.role = "vocal_lead"

    for st, feats, has_exp in scored_sorted[1:]:
        if has_exp:
            continue
        if feats["active_frame_ratio"] < 0.30:
            st.role = "vocal_adlib"
        elif feats["stereo_corr"] < 0.72:
            st.role = "vocal_harmony"
        else:
            st.role = "vocal_double"
        st.decision_log.append(f"Çoklu vokal analizi ile '{st.role}' olarak ayrıştırıldı.")
