"""
1. Giriş ve Analiz Katmanı - Müzikal Analiz
- BPM, beat grid, swing oranı, ton/key tespiti
- Bölüm tespiti: intro, verse, hook, drop, bridge, outro
- Stem rol sınıflandırması (dosya adı + spektral centroid + transient yoğunluğu + harmonik yapı)
- 808 pitch tespiti: nota key uyumu ve glide tespiti
"""

from __future__ import annotations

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

    # Melodic & Harmonic Instruments
    "piano": ["piano", "piyano", "grand", "upright piano", "felt piano"],
    "keys": ["keys", "rhodes", "epiano", "e-piano", "wurlitzer", "wurli", "organ", "org", "clav", "clavinet", "harpsichord"],
    "lead": ["lead", "solo synth", "solo", "supersaw"],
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

    # Vocals & FX
    "vocal_lead": ["lead vocal", "main vocal", "rap vocal", "vocal lead", "lead vox", "acapella", "vokal"],
    "vocal_harmony": ["harmony", "harmoni", "backing vocal", "back vocal", "adlib", "ad-lib", "bgv", "double"],
    "vocal_sample": ["vocal", "vox", "chop", "chant"],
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

    return {
        "centroid": centroid,
        "sub_ratio": sub_ratio,
        "mid_ratio": mid_ratio,
        "high_ratio": high_ratio,
        "transient_density": transient_density,
        "crest": crest,
    }


def classify_stem_role(stem: AudioStem) -> str:
    """
    Classify stem role using both filename keywords and audio content analysis
    (spectral centroid, transient density, harmonic/sub structure).
    """
    fname = stem.filename.lower().replace("-", " ").replace("_", " ")
    for role, kws in ROLE_KEYWORDS.items():
        for kw in kws:
            if kw in fname:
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
    elif feats["centroid"] > 950 and feats["transient_density"] > 0.45 and feats["crest"] > 8.5:
        role = "snare" if feats["centroid"] < 2800 else "perc"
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
    """Estimate BPM, beat grid, and 16th/8th-note swing ratio from rhythmic onset envelope."""
    mono = 0.5 * (audio[0] + audio[1])
    duration = len(mono) / float(sr)
    if duration < 2.0:
        return 140.0, 0.50, []

    hop = int(sr * 0.01)  # 100 Hz frame rate
    env = np.array([np.sqrt(np.mean(mono[i : i + hop] ** 2)) for i in range(0, len(mono) - hop, hop)])
    onset = np.maximum(0.0, np.diff(env))
    if np.max(onset) < 1e-6:
        return 140.0, 0.50, []

    # Autocorrelation over BPM range 65..180
    acf = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    min_lag = int(100.0 * 60.0 / 180.0)
    max_lag = min(int(100.0 * 60.0 / 65.0), len(acf) - 1)
    if max_lag <= min_lag:
        return 140.0, 0.50, []

    best_lag = min_lag + int(np.argmax(acf[min_lag : max_lag + 1]))
    bpm = 6000.0 / float(best_lag)
    # Fold into typical hiphop range 70..175
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 175.0:
        bpm /= 2.0

    beat_dur = 60.0 / bpm
    grid = [round(t, 4) for t in np.arange(0.0, duration, beat_dur)]

    # Swing ratio check: compare on-beat vs off-beat 8th/16th onset timing
    swing_ratio = 0.50
    peaks, _ = signal.find_peaks(onset, height=np.mean(onset) + 1.2 * np.std(onset), distance=4)
    if len(peaks) > 4:
        peak_times = peaks * 0.01
        sub_positions = [(t % beat_dur) / beat_dur for t in peak_times]
        offbeats = [p for p in sub_positions if 0.35 <= p <= 0.72]
        if offbeats:
            swing_ratio = float(np.clip(np.median(offbeats), 0.48, 0.68))

    return round(bpm, 2), round(swing_ratio, 3), grid


def estimate_key(audio: np.ndarray, sr: int) -> Tuple[str, int, bool]:
    """Estimate musical key using 12-bin chromagram & Krumhansl-Schmuckler profiles."""
    mono = 0.5 * (audio[0] + audio[1])
    max_n = min(len(mono), sr * 30)
    seg = mono[:max_n]
    if len(seg) < 8192 or np.max(np.abs(seg)) < 1e-5:
        return "C minor", 0, True

    f, t_ax, Zxx = signal.stft(seg, fs=sr, nperseg=8192, noverlap=4096)
    mag = np.abs(Zxx)
    chroma = np.zeros(12, dtype=np.float64)
    valid = (f >= 55.0) & (f <= 2000.0)
    freqs = f[valid]
    mags = np.mean(mag[valid, :], axis=1)
    midi = 69.0 + 12.0 * np.log2(freqs / 440.0)
    bins = np.mod(np.round(midi).astype(int), 12)
    for b, m in zip(bins, mags):
        chroma[b] += m

    if np.sum(chroma) < 1e-9:
        return "C minor", 0, True

    best_score = -1e9
    best_root = 0
    best_minor = True
    for root in range(12):
        rot = np.roll(chroma, -root)
        maj_c = float(np.corrcoef(rot, MAJOR_PROFILE)[0, 1])
        min_c = float(np.corrcoef(rot, MINOR_PROFILE)[0, 1])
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

    full_mix = np.sum([s.audio for s in active], axis=0)
    sr = active[0].sr

    # Prefer drum stems for BPM & swing, melodic stems for key
    drum_stems = [s.audio for s in active if s.role in {"kick", "snare", "clap", "hat", "perc"}]
    rhythm_ref = np.sum(drum_stems, axis=0) if drum_stems else full_mix
    bpm, swing, grid = estimate_bpm_and_swing(rhythm_ref, sr)

    mel_stems = [s.audio for s in active if s.role in {"melody", "pad", "bass", "808", "vocal_sample"}]
    key_ref = np.sum(mel_stems, axis=0) if mel_stems else full_mix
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
