"""
Distorted Studio & Master Studio - FastAPI Backend (64-bit Float Python DSP)
Supports 50MB+ WAV/FLAC stems, Stemless Beat Mixing, Hero Detection,
Loop Fatigue Prevention, Groove/Micro-timing Protection, 3 Characters + Producer DNA,
Codec-Aware Output, Diagnostic Advisor, Psychoacoustics, Beat Tape Consistency & Decision Trace.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from dsp import (
    GENRE_PROFILES,
    AudioStem,
    ProducerDNA,
    align_kick_808,
    analyze_groove_microtiming,
    analyze_musical_features,
    auto_detect_genre,
    apply_anti_fatigue_variations,
    apply_dynamic_demasking,
    apply_missing_fundamental,
    apply_section_automation,
    codec_aware_compensate,
    compute_k_weighted_lufs,
    compute_masking_matrix,
    detect_hero_elements,
    extract_hook_preview,
    gain_stage_stems,
    generate_three_characters,
    load_audio_64bit,
    master_bus_process,
    match_reference_track,
    prepare_stems,
    process_buses,
    process_buses_and_aux,
    stage_pre_master_headroom,
    VOCAL_ROLES,
    process_channel_by_role,
    process_spatial_stage,
    psychoacoustic_analysis,
    run_diagnostic_advisor,
    run_quality_control,
    save_wav,
    select_builtin_reference,
    separate_stems_confidence,
    apply_mono_safe_immersive,
    apply_section_lighting,
    resolve_shape_collisions,
    compute_harshness_map,
    detect_bpm_ambiguity,
    detect_lossy_source,
    dynamic_subsonic_filter,
    key_aware_resonance_check,
    multi_codec_test,
    multi_stage_loudness_and_punch_guard,
    oversampled_band_saturation,
    phase_rotation_symmetry,
    process_808_note_by_note,
    PairedMixTasteModel,
    apply_analog_character,
    apply_hit_level_automation,
    layer_or_reinforce_weak_sample,
    detect_and_duck_melody_bass_clash,
    detect_baked_fx,
    manage_noise_floor,
    place_producer_tag_smart,
    prepare_loop_ready_export,
    tune_kick_to_808,
    build_arrangement_plan,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(BASE_DIR, "workspace_sessions")
PRESETS_FILE = os.path.join(BASE_DIR, "presets.json")
DNA_FILE = os.path.join(BASE_DIR, "producer_dna.json")
os.makedirs(WORK_DIR, exist_ok=True)

app = FastAPI(title="Distorted Studio (64-bit Float DSP)")
SESSIONS: Dict[str, Dict[str, object]] = {}
DNA = ProducerDNA(DNA_FILE)


class MixRequest(BaseModel):
    session_id: str
    genre: str = "trap"
    workflow_mode: str = "mix_master"
    output_mode: str = "streaming_master"
    vocal_mode: bool = True
    codec_aware: bool = True
    mp3_bitrate: int = 320
    anti_fatigue_budget: float = 0.45
    beat_tape_mode: str = "unique"  # unified | unique
    immersive_amount: float = 0.55
    analog_character: str = "console"
    reinforce_weak_samples: bool = True
    hit_level_automation: bool = True
    auto_tune_kick: bool = True
    loop_ready_export: bool = False
    arrangement_level: int = 4
    platform: str = "beat_store"
    locked_stems: List[str] = []
    macros: Dict[str, float] = {
        "punch": 0.5,
        "warmth": 0.5,
        "brightness": 0.5,
        "width": 0.5,
        "loudness": 0.5,
        "808_aggression": 0.5,
    }




def _format_mix_report_txt(
    req: "MixRequest",
    analysis: object,
    hero_info: Dict[str, object],
    fatigue_before: float,
    fatigue_after: float,
    groove_info: Dict[str, object],
    codec_info: Dict[str, object],
    master_stats: Dict[str, object],
    qc: Dict[str, object],
    work_stems: List[AudioStem],
    logs: Dict[str, List[str]],
) -> str:
    lines = [
        "================================================================",
        "DISTORTED STUDIO - DETAYLI MIX VE MASTERING RAPORU",
        "================================================================",
        f"Tür / Profil       : {req.genre.upper()}",
        f"Çıktı Modu         : {req.output_mode}",
        f"BPM / Ton (Key)    : {getattr(analysis, 'bpm', '?')} BPM / {getattr(analysis, 'key', '?')}",
        f"Vokal Modu         : {'Aktif (1-3 kHz Cep Açıldı)' if req.vocal_mode else 'Kapalı'}",
        f"Codec-Aware        : {'Aktif (' + str(req.mp3_bitrate) + ' kbps MP3)' if req.codec_aware else 'Kapalı'}",
        f"Analog Karakter    : {req.analog_character}",
        "",
        "--- 1. KAHRAMAN ELEMAN, GROOVE VE LOOP YORGUNLUĞU ---",
        f"Kahraman Eleman    : {hero_info.get('hero_stem', 'Belirlenmedi')} (Transient ve tınısı korundu, diğer kanallar dinamik EQ ile yol verdi)",
        f"Loop Yorgunluğu    : {fatigue_before} -> {fatigue_after} (4/8 bar sınırlarında varyasyon bütçesi uygulandı)",
        f"Groove / Timing    : Swing {groove_info.get('swing_ratio', 0.5)} (Kasıtlı gecikmeler hizalanmadı, sadece faz/polarite düzeltildi)",
        "",
        "--- 2. MASTERING, LOUDNESS VE MONO-ÖNCE KAPILARI ---",
        f"Integrated LUFS    : {master_stats.get('integrated_lufs', '?')} LUFS",
        f"True Peak          : {master_stats.get('true_peak_dbtp', '?')} dBTP",
        f"Mono Uyumluluk     : {qc.get('mono_correlation', '?')} (Çekirdek <120 Hz kilitli mono)",
    ]
    if codec_info:
        lines.append(
            f"Codec Telafisi     : {codec_info.get('simulated_codec', '')} | Ölçülen Sub Kaybı: {codec_info.get('measured_sub_loss_db', 0)} dB | Telafi: +{codec_info.get('applied_pre_compensation_db', 0)} dB @62Hz"
        )
    lines.extend(["", "--- 3. KANAL BAZLI İŞLEMLER (MIXED STEMS) ---"])
    for st in work_stems:
        if st.diagnostics.is_empty:
            continue
        lines.append(f"• {st.name} [{st.role.upper()}]: " + ("; ".join(st.decision_log[-3:]) if st.decision_log else "Gain staging, role EQ/comp ve maskeleme uygulandı."))
    lines.extend(["", "--- 4. SİSTEM KARAR İZİ ---"])
    for cat, items in logs.items():
        if items:
            lines.append(f"[{cat.upper()}] " + " | ".join(items[:4]))
    lines.append("")
    return "\n".join(lines)


def _interpret_ai_revision(message: str, current_macros: Dict[str, float], current_stem_gains: Dict[str, float]) -> Dict[str, object]:
    m = message.lower()
    macros = dict(current_macros)
    stem_gains = dict(current_stem_gains)
    actions: List[str] = []

    def clamp01(v: float) -> float:
        return round(max(0.0, min(1.0, v)), 2)

    if any(k in m for k in ["808", "sub", "bas"]):
        if any(k in m for k in ["az", "kıs", "fazla", "boğuk", "şiş", "çok"]):
            macros["808_aggression"] = clamp01(macros.get("808_aggression", 0.5) - 0.18)
            stem_gains["808"] = round(stem_gains.get("808", 0.0) - 2.0, 1)
            actions.append("808 seviyesi -2.0 dB kısıldı ve 808 agresifliği düşürüldü")
        elif any(k in m for k in ["art", "aç", "güç", "vursun", "eksik", "zayıf", "daha"]):
            macros["808_aggression"] = clamp01(macros.get("808_aggression", 0.5) + 0.18)
            stem_gains["808"] = round(stem_gains.get("808", 0.0) + 1.8, 1)
            actions.append("808 seviyesi +1.8 dB açıldı ve sub doygunluğu artırıldı")

    if "kick" in m or "vuruş" in m or "punch" in m:
        if any(k in m for k in ["az", "kıs", "fazla", "çok"]):
            macros["punch"] = clamp01(macros.get("punch", 0.5) - 0.18)
            stem_gains["kick"] = round(stem_gains.get("kick", 0.0) - 1.5, 1)
            actions.append("Kick/Punch şiddeti azaltıldı (-1.5 dB)")
        else:
            macros["punch"] = clamp01(macros.get("punch", 0.5) + 0.20)
            stem_gains["kick"] = round(stem_gains.get("kick", 0.0) + 1.8, 1)
            actions.append("Kick gövdesi +1.8 dB öne çıkarıldı ve transient punch artırıldı")

    if any(k in m for k in ["hat", "hi-hat", "hihat", "tiz", "parlak", "sert", "kulak"]):
        if any(k in m for k in ["sert", "fazla", "bat", "parlak", "kıs", "azalt", "yüksek"]):
            macros["brightness"] = clamp01(macros.get("brightness", 0.5) - 0.20)
            stem_gains["hat"] = round(stem_gains.get("hat", 0.0) - 2.0, 1)
            actions.append("Tiz parlaklık yumuşatıldı ve hi-hat seviyesi -2.0 dB kısıldı")
        else:
            macros["brightness"] = clamp01(macros.get("brightness", 0.5) + 0.18)
            stem_gains["hat"] = round(stem_gains.get("hat", 0.0) + 1.5, 1)
            actions.append("Üst frekans açıklığı ve hi-hat parlaklığı artırıldı")

    if any(k in m for k in ["snare", "clap", "trampet"]):
        if any(k in m for k in ["kıs", "fazla", "sert"]):
            stem_gains["snare"] = round(stem_gains.get("snare", 0.0) - 1.5, 1)
            actions.append("Snare/Clap seviyesi -1.5 dB geri çekildi")
        else:
            stem_gains["snare"] = round(stem_gains.get("snare", 0.0) + 1.8, 1)
            actions.append("Snare/Clap +1.8 dB öne çıkarıldı")

    if any(k in m for k in ["geniş", "stereo", "dar", "alan", "uzay"]):
        if any(k in m for k in ["daralt", "fazla", "mono"]):
            macros["width"] = clamp01(macros.get("width", 0.5) - 0.20)
            actions.append("Stereo genişlik daraltıldı (mono odak güçlendirildi)")
        else:
            macros["width"] = clamp01(macros.get("width", 0.5) + 0.20)
            actions.append("Side kanalı ve stereo genişlik artırıldı (sub mono korundu)")

    if any(k in m for k in ["sıcak", "warm", "analog", "soğuk", "dijital", "çamur", "boğuk"]):
        if any(k in m for k in ["çamur", "boğuk", "temiz", "soğuklaştır"]):
            macros["warmth"] = clamp01(macros.get("warmth", 0.5) - 0.15)
            macros["brightness"] = clamp01(macros.get("brightness", 0.5) + 0.12)
            actions.append("300 Hz çevresi temizlendi, netlik artırıldı")
        else:
            macros["warmth"] = clamp01(macros.get("warmth", 0.5) + 0.20)
            actions.append("Analog sıcaklık ve harmonik doygunluk artırıldı")

    if any(k in m for k in ["ses", "loud", "yüksek", "kısık", "güçlü", "lufs"]):
        if any(k in m for k in ["kıs", "azalt", "ezil", "çok"]):
            macros["loudness"] = clamp01(macros.get("loudness", 0.5) - 0.18)
            actions.append("Master loudness baskısı gevşetildi (daha fazla dinamik aralık)")
        else:
            macros["loudness"] = clamp01(macros.get("loudness", 0.5) + 0.18)
            actions.append("Master loudness ve clipping headroom artırıldı")

    if any(k in m for k in ["melodi", "sample", "synth", "piyano", "gitar"]):
        if any(k in m for k in ["kıs", "geri", "fazla"]):
            stem_gains["melody"] = round(stem_gains.get("melody", 0.0) - 1.8, 1)
            actions.append("Melodi/Sample grubu -1.8 dB geri çekildi")
        else:
            stem_gains["melody"] = round(stem_gains.get("melody", 0.0) + 1.5, 1)
            actions.append("Melodi/Sample grubu +1.5 dB öne alındı")

    if not actions:
        macros["punch"] = clamp01(macros.get("punch", 0.5) + 0.08)
        macros["brightness"] = clamp01(macros.get("brightness", 0.5) + 0.08)
        actions.append("Genel netlik ve punch dengesi hafifçe iyileştirildi")

    reply = "Anlaşıldı! " + "; ".join(actions) + ". Mix yeniden işlenip önizleme ve ZIP paketi güncellendi."
    return {"reply": reply, "macros": macros, "stem_gains": stem_gains, "actions": actions}


def _build_export_bundle(
    out_dir: str,
    genre: str,
    output_mode: str,
    mp3_bitrate: int,
    work_stems: List[AudioStem],
    master_24_path: str,
    hook_15s_path: str,
    report_txt: str,
) -> Tuple[str, bool]:
    import shutil
    import subprocess
    import zipfile

    stems_dir = os.path.join(out_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)
    stem_files: List[Tuple[str, str]] = []
    for idx, st in enumerate(work_stems):
        if st.diagnostics.is_empty:
            continue
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in st.name).strip("_") or f"stem_{idx+1}"
        sp = os.path.join(stems_dir, f"{idx+1:02d}_{safe}_{st.role}_mixed_24bit.wav")
        save_wav(sp, st.audio, st.sr, bit_depth=24)
        stem_files.append((sp, f"stems/{os.path.basename(sp)}"))

    mp3_path = os.path.join(out_dir, f"master_{genre}_{mp3_bitrate}kbps.mp3")
    has_mp3 = False
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    if ffmpeg_bin:
        try:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", master_24_path, "-codec:a", "libmp3lame", "-b:a", f"{mp3_bitrate}k", mp3_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=120,
            )
            has_mp3 = os.path.exists(mp3_path)
        except Exception:
            has_mp3 = False

    report_path = os.path.join(out_dir, "mix_raporu.txt")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write(report_txt)

    bundle_path = os.path.join(out_dir, f"DistortedStudio_Export_{genre}_{mp3_bitrate}k.zip")
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(master_24_path, os.path.basename(master_24_path))
        if os.path.exists(hook_15s_path):
            zf.write(hook_15s_path, os.path.basename(hook_15s_path))
        if has_mp3:
            zf.write(mp3_path, os.path.basename(mp3_path))
        else:
            zf.writestr(
                "MP3_BILGI.txt",
                f"Bu cihazda ffmpeg bulunmadigi icin {mp3_bitrate} kbps MP3 kodlamasi atlandi; "
                "tum mixli stemler ve 24-bit Master WAV eksiksiz eklendi.\n",
            )
        for sp, arc in stem_files:
            zf.write(sp, arc)
        zf.write(report_path, "mix_raporu.txt")

    return bundle_path, has_mp3


def _get_session(session_id: str) -> Dict[str, object]:
    if session_id not in SESSIONS:
        sess_dir = os.path.join(WORK_DIR, session_id)
        os.makedirs(sess_dir, exist_ok=True)
        SESSIONS[session_id] = {
            "dir": sess_dir,
            "stems": [],
            "reference_path": None,
            "history": [],
            "history_idx": -1,
            "last_report": None,
        }
    return SESSIONS[session_id]


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(BASE_DIR, "templates", "index.html")
    if not os.path.exists(html_path):
        return HTMLResponse("<h1>Distorted Studio API Running</h1>")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.post("/api/session/new")
def create_session():
    sid = uuid.uuid4().hex[:12]
    _get_session(sid)
    return {"session_id": sid, "genres": GENRE_PROFILES, "producer_dna": DNA.profile}


@app.post("/api/upload_stems")
async def upload_stems(session_id: str = Form(...), files: List[UploadFile] = File(...)):
    sess = _get_session(session_id)
    upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
    os.makedirs(upload_dir, exist_ok=True)

    loaded: List[AudioStem] = []
    for uf in files:
        safe_name = os.path.basename(uf.filename or f"stem_{uuid.uuid4().hex[:6]}.wav")
        dest = os.path.join(upload_dir, safe_name)
        with open(dest, "wb") as out_f:
            while True:
                chunk = await uf.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
        stem = AudioStem(name=os.path.splitext(safe_name)[0], filename=safe_name, audio=audio, sr=sr)
        stem.diagnostics.original_sr = orig_sr
        stem.diagnostics.original_bit_depth = orig_bd
        loaded.append(stem)

    prepared = prepare_stems(loaded)
    analysis = analyze_musical_features(prepared)
    sess["stems"] = prepared
    sess["analysis"] = analysis
    det_genre = auto_detect_genre(prepared, analysis)
    return {"session_id": session_id, "stem_count": len(prepared), "bpm": analysis.bpm, "key": analysis.key, "detected_genre": det_genre}


@app.post("/api/mix")
def run_automix(req: MixRequest):
    sess = _get_session(req.session_id)
    raw_stems: List[AudioStem] = sess.get("stems", [])  # type: ignore
    if not raw_stems:
        raise HTTPException(status_code=400, detail="Önce stem dosyalarını yükleyin.")

    work_stems = [
        AudioStem(
            name=s.name,
            filename=s.filename,
            audio=s.audio.copy(),
            sr=s.sr,
            role=s.role,
            locked=(s.name in req.locked_stems),
            diagnostics=s.diagnostics,
            decision_log=list(s.decision_log),
        )
        for s in raw_stems
    ]
    analysis = sess.get("analysis") or analyze_musical_features(work_stems)
    prof = GENRE_PROFILES.get(req.genre, GENRE_PROFILES["trap"])
    sr = work_stems[0].sr

    hero_info = detect_hero_elements(work_stems, analysis)
    groove_info = analyze_groove_microtiming(work_stems, analysis.bpm)
    fatigue_before, fatigue_after, fatigue_logs = apply_anti_fatigue_variations(
        work_stems, analysis.bpm, budget=req.anti_fatigue_budget
    )
    advisor_issues = run_diagnostic_advisor(work_stems, analysis)

    gain_stage_stems(work_stems)
    for st in work_stems:
        db_adj = float(req.stem_gains.get(st.role, req.stem_gains.get(st.name, 0.0)))
        if abs(db_adj) > 0.05:
            st.audio = st.audio * (10.0 ** (db_adj / 20.0))
            st.decision_log.append(f'Asistan revizyonu: {db_adj:+.1f} dB')
    for st in work_stems:
        if st.name == hero_info.get("hero_stem"):
            continue  # Protect hero transient & tone
        process_channel_by_role(st, bpm=analysis.bpm, macros=req.macros, genre=req.genre)

    kick = next((s for s in work_stems if s.role == "kick" and not s.diagnostics.is_empty), None)
    sub808 = next((s for s in work_stems if s.role == "808" and not s.diagnostics.is_empty), None)
    if kick is not None:
        tune_kick_to_808(kick, sub808, analysis.pitch_808_hz, auto_tune=req.auto_tune_kick)
        phase_rotation_symmetry(kick)
    if sub808 is not None:
        phase_rotation_symmetry(sub808)
        process_808_note_by_note(sub808)
        oversampled_band_saturation(sub808)
        apply_missing_fundamental(sub808)
    for st in work_stems:
        detect_lossy_source(st)
        detect_baked_fx(st)
        manage_noise_floor(st, req.genre, is_hero=(st.name == hero_info.get("hero_stem")))
        if st.role in {"melody", "pad"}:
            detect_and_duck_melody_bass_clash(st, analysis.pitch_808_hz)
        key_aware_resonance_check(st, analysis)
        layer_or_reinforce_weak_sample(st, analysis, enable_reinforce=req.reinforce_weak_samples)
        if req.hit_level_automation:
            apply_hit_level_automation(st, amount=0.55)
    align_kick_808(kick, sub808, bpm=analysis.bpm)

    matrix = compute_masking_matrix(work_stems)
    demask_logs = apply_dynamic_demasking(work_stems, matrix)
    spatial_logs = process_spatial_stage(
        work_stems, genre_width_mult=float(prof["width_mult"]), macro_width=float(req.macros.get("width", 0.5))
    )
    shape_profiles, shape_logs, shape_clarity = resolve_shape_collisions(work_stems)
    buses, bus_logs, bus_telemetry = process_buses_and_aux(work_stems, bpm=analysis.bpm, genre=req.genre, macros=req.macros)
    imm_audio, imm_stats, imm_logs = apply_mono_safe_immersive(work_stems, analysis, immersive_amount=req.immersive_amount)
    imm_audio = imm_audio + buses["aux_reverb"] + buses["aux_delay"]
    combined, light_logs = apply_section_lighting(imm_audio, sr, analysis)
    automated, auto_logs = apply_section_automation(combined, sr, analysis, vocal_mode=req.vocal_mode)
    _has_voc = any(s.role in VOCAL_ROLES and not s.diagnostics.is_empty for s in work_stems)
    automated, _pm_b, _pm_t, _pm_l = stage_pre_master_headroom(automated, has_vocals=_has_voc)
    auto_logs.append(_pm_l)

    auto_ref = select_builtin_reference(work_stems, req.genre)
    ref_logs: List[str] = [f"Dahili referans profili seçildi: {auto_ref['label']}"]
    if sess.get("reference_path"):
        ref_audio, _, _, _ = load_audio_64bit(str(sess["reference_path"]))
        automated, ref_logs = match_reference_track(automated, ref_audio, sr)

    codec_info = {}
    if req.codec_aware:
        automated, codec_info = codec_aware_compensate(automated, sr, bitrate_kbps=req.mp3_bitrate)

    automated, _ = dynamic_subsonic_filter(automated, sr)
    automated, analog_desc = apply_analog_character(automated, sr, character=req.analog_character, amount=float(req.macros.get("warmth", 0.5)))
    mastered, master_stats, master_logs = master_bus_process(
        automated, sr, genre=req.genre, output_mode=req.output_mode, macros=req.macros
    )
    _, punch_guard = multi_stage_loudness_and_punch_guard(kick, sub808, buses["drum"], automated, sr, target_lufs=float(prof["target_lufs"]))
    multi_codecs = multi_codec_test(mastered, sr)
    harshness = compute_harshness_map(mastered, sr)
    bpm_ambiguity = detect_bpm_ambiguity(analysis.bpm)
    arrangement = build_arrangement_plan(work_stems, analysis, genre=req.genre, max_intervention_level=req.arrangement_level, platform=req.platform, hero_stem_name=hero_info.get("hero_stem"))
    qc = run_quality_control(mastered, sr)
    psy = psychoacoustic_analysis(mastered, sr)
    characters = generate_three_characters(req.macros)
    h_start, h_end = extract_hook_preview(mastered, sr, analysis)

    out_dir = os.path.join(str(sess["dir"]), "exports")
    os.makedirs(out_dir, exist_ok=True)
    master_24 = os.path.join(out_dir, f"master_{req.genre}_{req.output_mode}_24bit.wav")
    hook_15s = os.path.join(out_dir, f"hook_preview_15s_{req.genre}.wav")
    if req.loop_ready_export:
        mastered = prepare_loop_ready_export(mastered, sr)
    save_wav(master_24, mastered, sr, bit_depth=24)
    save_wav(hook_15s, mastered[:, h_start:h_end], sr, bit_depth=24)
    bundle_zip, has_mp3 = _build_export_bundle(
        out_dir=out_dir,
        genre=req.genre,
        output_mode=req.output_mode,
        mp3_bitrate=req.mp3_bitrate,
        work_stems=work_stems,
        master_24_path=master_24,
        hook_15s_path=hook_15s,
        report_txt=_format_mix_report_txt(req, analysis, hero_info, fatigue_before, fatigue_after, groove_info, codec_info, master_stats, qc, work_stems, {"demasking": demask_logs, "spatial": spatial_logs, "buses": bus_logs, "automation": auto_logs, "reference": ref_logs, "master": master_logs}),
    )
    sess["last_export_path"] = master_24
    sess["last_hook_path"] = hook_15s
    sess["last_bundle_path"] = bundle_zip

    return {
        "session_id": req.session_id,
        "export_url": f"/api/export/{req.session_id}?kind=master",
        "hook_url": f"/api/export/{req.session_id}?kind=hook",
        "bundle_url": f"/api/export/{req.session_id}?kind=bundle",
        "mp3_included": has_mp3,
        "hero": hero_info,
        "loop_fatigue": {"before": fatigue_before, "after": fatigue_after, "logs": fatigue_logs},
        "groove": groove_info,
        "diagnostic_advisor": advisor_issues,
        "codec_aware": codec_info,
        "psychoacoustics": psy,
        "characters": characters,
        "producer_dna": DNA.profile,
        "master_stats": master_stats,
        "shape_system": {"profiles": shape_profiles, "clarity_score": shape_clarity, "logs": shape_logs},
        "immersive_gate": imm_stats,
        "punch_guard": punch_guard,
        "multi_codec": multi_codecs,
        "harshness_map": harshness,
        "bpm_ambiguity": bpm_ambiguity,
        "arrangement": arrangement,
        "qc": qc,
        "logs": {"demasking": demask_logs, "spatial": spatial_logs, "buses": bus_logs, "automation": auto_logs, "reference": ref_logs, "master": master_logs},
    }


@app.post("/api/dna/choose")
def choose_character(macros: Dict[str, float]):
    updated = DNA.update_from_choice(macros)
    return {"status": "learned", "producer_dna": updated}


@app.post("/api/dna/reject")
def reject_decision(param_key: str = Form(...), param_delta: float = Form(0.1)):
    updated = DNA.penalize_parameter(param_key, param_delta)
    return {"status": "reverted_and_learned", "producer_dna": updated}


@app.post("/api/ai_revise")
def ai_revise(payload: Dict[str, object]):
    msg = str(payload.get("message", ""))
    cur_macros = dict(payload.get("macros") or {})
    cur_gains = dict(payload.get("stem_gains") or {})
    res = _interpret_ai_revision(msg, cur_macros, cur_gains)
    DNA.update_from_choice(res["macros"])
    return res
