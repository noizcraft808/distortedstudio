"""
Distorted Studio & Master Studio - Pydroid 3 / Zero-Web-Dependency Launcher
Sadece Python standart kutuphanesi (http.server) + numpy + scipy kullanir.
FastAPI, uvicorn, pydantic veya Rust gerektirmez. Pydroid 3'te Play (▶) tusuna basin.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
import hashlib
import hmac
import base64
import io
import re
import math
import time
import tempfile
import numpy as np
import os
import threading
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if hasattr(sys, "_MEIPASS"):
    _ROOT_DIR = sys._MEIPASS
elif os.path.exists(os.path.join(_THIS_DIR, "templates")):
    _ROOT_DIR = _THIS_DIR
elif os.path.exists(os.path.join(os.path.dirname(sys.executable), "templates")):
    _ROOT_DIR = os.path.dirname(sys.executable)
elif os.path.exists(os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "Resources", "templates"))):
    _ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "Resources"))
else:
    _ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from dsp.musical_analysis import promote_single_beat_stem, refine_vocal_subroles
from dsp.onnx_neural_engine import MODELS_DIR, get_neural_status
from dsp.pro_vocal_suite import align_vocal_dtw_fine, auto_comp_double_vocals, process_master_vocal_bus, track_beat_chord_progression
from dsp.vocal_engine import (analyze_vocal_repair_hotspots, generate_vocal_harmony_tracks, comp_vocal_takes_by_regions, analyze_polyphonic_vocal_notes, split_vocal_breath_channel, align_lyrics_to_vocal_syllables)
from dsp.onnx_neural_engine import start_curated_onnx_download, get_download_progress, delete_curated_onnx_model
from dsp.vst_host_scanner import scan_vst_directory, load_vst_catalog
from dsp.pro_master_dsp import match_dynamic_crest_and_width
from dsp.sampler_sequencer import (
    detect_oneshot_root_midi,
    detect_transient_slices,
    midi_to_note_name,
    render_advanced_step_sequencer,
    render_piano_roll_melody,
    render_playlist_arrangement,
    apply_playlist_automation,
    export_notes_to_midi_bytes,
    _resample_oneshot,
    _time_stretch_keep_pitch,
)
from dsp.flagship_v6_engine import (
    apply_32band_spectral_trackspacer,
    apply_linear_phase_multiband_and_8x_limiter,
    apply_stem_timeline_offsets,
    apply_vinyl_elliptical_protection,
    clone_reference_dynamics_and_width,
    render_atmos_binaural_preview,
)
from dsp import (
    GENRE_PROFILES,
    AudioStem,
    ProducerDNA,
    align_kick_808,
    analyze_groove_microtiming,
    analyze_musical_features,
    auto_detect_genre,
    apply_analog_character,
    apply_anti_fatigue_variations,
    apply_dynamic_demasking,
    apply_hit_level_automation,
    apply_missing_fundamental,
    apply_mono_safe_immersive,
    apply_section_automation,
    apply_section_lighting,
    build_arrangement_plan,
    codec_aware_compensate,
    compute_harshness_map,
    compute_masking_matrix,
    detect_and_duck_melody_bass_clash,
    detect_baked_fx,
    detect_bpm_ambiguity,
    detect_hero_elements,
    detect_lossy_source,
    dynamic_sub_and_vocal_pocket,
    parallel_drum_glue,
    spectral_stem_unmasking,
    micro_depth_stage,
    sub_sample_phase_lock,
    perceptual_stem_balancer,
    apple_spatial_binaural_stage,
    sub_harmonic_phase_lock,
    vocal_air_pocket_carve,
    analyze_vocal_melodyne_notes,
    analyze_vocal_arrangement_suggestions,
    apply_vocal_arrangement_fx,
    align_vocal_stacks_vocalign,
    apply_vocal_punchline_beat_drop,
    generate_key_aware_midi_bytes,
    carve_dynamic_vocal_pocket_on_stems,
    analyze_vocal_presence,
    process_vocal_recording_chain,
    separate_stereo_to_4stems,
    transient_sustain_split_process,
    dynamic_subsonic_filter,
    extract_hook_preview,
    compute_k_weighted_lufs,
    gain_stage_stems,
    generate_three_characters,
    key_aware_resonance_check,
    layer_or_reinforce_weak_sample,
    load_audio_64bit,
    manage_noise_floor,
    master_bus_process,
    compute_commercial_readiness_score,
    match_reference_track,
    multi_codec_test,
    multi_stage_loudness_and_punch_guard,
    oversampled_band_saturation,
    phase_rotation_symmetry,
    prepare_loop_ready_export,
    prepare_stems,
    process_808_note_by_note,
    process_buses,
    process_buses_and_aux,
    stage_pre_master_headroom,
    VOCAL_ROLES,
    process_channel_by_role,
    process_spatial_stage,
    psychoacoustic_analysis,
    resolve_shape_collisions,
    run_diagnostic_advisor,
    run_quality_control,
    save_wav,
    select_builtin_reference,
    tune_kick_to_808,
    fix_out_of_key_808,
    apply_spectral_noise_print,
    apply_strip_silence_zero_click,
    synthesize_sub_octave_body,
    apply_z_axis_depth_staging,
    apply_adlib_auto_pan_throw,
    generate_mastering_certificate_pdf,
    resynthesize_drums_and_808,
    generate_dolby_atmos_adm_bwf,
    PRODUCTION_STRICT,
    get_device_hwid,
    detect_debugger_or_tamper,
    verify_signed_license_token,
    detect_running_daws,
    scan_bridge_folder,
    parse_reaper_rpp,
    open_folder_in_os,
    classify_stem_by_dsp,
    get_default_bridge_dir,
    parse_ableton_als,
    parse_fl_studio_flp,
    analyze_channel_baked_fx,
    apply_dynamic_resonance_suppressor,
    apply_perceptual_tonal_balance,
    apply_console_tape_character,
    audit_streaming_platforms,
    generate_ai_mix_assistant_plan,
)

import sys
BASE_DIR = _ROOT_DIR
APP_DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.dirname(sys.executable)), "DistortedStudio") if getattr(sys, "frozen", False) else BASE_DIR
WORK_DIR = os.path.join(APP_DATA_DIR, "workspace_sessions")
DNA_FILE = os.path.join(APP_DATA_DIR, "producer_dna.json")
os.makedirs(WORK_DIR, exist_ok=True)

SESSIONS: Dict[str, Dict[str, object]] = {}
COLAB_ROOMS_FILE = os.path.join(APP_DATA_DIR, "colab_rooms.json")
def _load_colab_rooms() -> Dict[str, Dict[str, Any]]:
    try:
        if os.path.exists(COLAB_ROOMS_FILE):
            with open(COLAB_ROOMS_FILE, "r", encoding="utf-8") as rf:
                data = json.load(rf)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}

def _save_colab_rooms() -> None:
    try:
        os.makedirs(APP_DATA_DIR, exist_ok=True)
        slim = {}
        for k, v in COLAB_ROOMS.items():
            slim[k] = {
                "code": v.get("code", k),
                "pin": v.get("pin", ""),
                "members": v.get("members", []),
                "events": (v.get("events") or [])[-80:],
            }
        with open(COLAB_ROOMS_FILE, "w", encoding="utf-8") as wf:
            json.dump(slim, wf, ensure_ascii=False)
    except Exception:
        pass

COLAB_ROOMS: Dict[str, Dict[str, Any]] = _load_colab_rooms()
_LAST_TTL_CLEANUP = 0.0
_NATIVE_REC_STATE: Dict[str, Any] = {"recording": False, "frames": [], "sr": 48000, "stream": None}
_NATIVE_PLAYER_LOCK = threading.RLock()
_NATIVE_PLAYER: Dict[str, Any] = {
    "playing": False,
    "stems": [],
    "pos": 0,
    "max_n": 0,
    "loop": True,
    "sr": 48000,
    "stream": None,
}


def _stop_native_asio_stream() -> None:
    with _NATIVE_PLAYER_LOCK:
        stream = _NATIVE_PLAYER.get("stream")
        _NATIVE_PLAYER["playing"] = False
        _NATIVE_PLAYER["stream"] = None
        _NATIVE_PLAYER["pos"] = 0
    if stream is not None:
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
DAW_PLUGIN_BUFFER: List[Dict[str, Any]] = []
DAW_LIVE_INSTANCES: Dict[str, Dict[str, Any]] = {}
DAW_REMOTE_COMMANDS: Dict[str, Dict[str, Any]] = {}
DAW_PLUGIN_DIR = os.path.join(APP_DATA_DIR, "daw_plugin_ingest")
os.makedirs(DAW_PLUGIN_DIR, exist_ok=True)
DNA = ProducerDNA(DNA_FILE)

import urllib.request
import tempfile

def _load_local_version_meta():
    vpath = os.path.join(BASE_DIR, "version.json")
    default = {
        "engine_version": "9.2.6",
        "ui_version": "9.2.6",
        "manifest_url": "https://raw.githubusercontent.com/noizcraft808/distortedstudio/main/version.json",
        "ui_url": "https://raw.githubusercontent.com/noizcraft808/distortedstudio/main/templates/index.html",
        "installer_url": "https://github.com/noizcraft808/distortedstudio/releases/latest/download/DistortedStudio_Setup.exe",
        "release_notes": "",
    }
    if os.path.exists(vpath):
        try:
            with open(vpath, "r", encoding="utf-8") as vf:
                default.update(json.load(vf))
        except Exception:
            pass
    return default

_LOCAL_META = _load_local_version_meta()
APP_VERSION = str(_LOCAL_META.get("engine_version", "1.0.0"))
UI_CACHE_DIR = os.path.join(APP_DATA_DIR, "ui_cache")
CACHED_HTML = os.path.join(UI_CACHE_DIR, "index.html")
UI_VER_FILE = os.path.join(UI_CACHE_DIR, "ui_version.txt")


import urllib.error
from datetime import datetime, timezone, timedelta

AUTH_CONFIG_FILE = os.path.join(BASE_DIR, "auth_config.json")
AUTH_SESSION_FILE = os.path.join(APP_DATA_DIR, "auth_session.dat")
_LEGACY_SESSION_FILE = os.path.join(APP_DATA_DIR, "auth_session.json")

import base64
import hashlib
import hmac
import platform
import time

# Degistirilemez cekirdek guvenlik sabitleri (auth_config.json ile devre disi birakilamaz)
_CORE_SUPABASE_URL = "https://xyiplkzhxweucvruaast.supabase.co"
_CORE_SUPABASE_KEY = "sb_publishable_mzRwUGxMHHXEHBfbXWDZVw_I3n5uKyT"
_CORE_FREE_LIMITS = {
    "max_stems": 4,
    "allow_wav_24bit": False,
    "allow_mp3_320": False,
    "allow_ultra_dsp": False,
    "allow_ai_arrange": False,
}
_APP_SEAL_SALT = b"DS_64BIT_ULTRA_2026_ANTI_TAMPER_V2"
_MAX_OFFLINE_GRACE_SEC = 86400  # 24 saat cevrimdisi tolerans

def _get_machine_hwid() -> str:
    parts = [platform.node(), str(uuid.getnode()), sys.platform, os.path.expanduser("~")]
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
                val, _ = winreg.QueryValueEx(k, "MachineGuid")
                parts.append(str(val))
        except Exception:
            pass
    else:
        for mid_path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            if os.path.exists(mid_path):
                try:
                    with open(mid_path, "r", encoding="utf-8") as mf:
                        parts.append(mf.read().strip())
                    break
                except Exception:
                    pass
    raw = "|".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()

def _derive_seal_key(hwid: str) -> bytes:
    return hashlib.sha256(hwid.encode("utf-8") + _APP_SEAL_SALT).digest()

def _xor_obfuscate(data: bytes, key: bytes) -> bytes:
    klen = len(key)
    return bytes(b ^ key[i % klen] for i, b in enumerate(data))

def _seal_session(data: Dict[str, Any]) -> str:
    hwid = _get_machine_hwid()
    payload_dict = dict(data)
    payload_dict["hwid"] = hwid
    payload_dict.setdefault("verified_at", int(time.time()))
    raw = json.dumps(payload_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    key = _derive_seal_key(hwid)
    obf = _xor_obfuscate(raw, key)
    b64 = base64.urlsafe_b64encode(obf).decode("ascii")
    sig = hmac.new(key, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"DS2.{b64}.{sig}"

def _unseal_session(token_str: str) -> Optional[Dict[str, Any]]:
    try:
        parts = token_str.strip().split(".")
        if len(parts) != 3 or parts[0] != "DS2":
            return None
        _, b64, sig = parts
        hwid = _get_machine_hwid()
        key = _derive_seal_key(hwid)
        expected_sig = hmac.new(key, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        obf = base64.urlsafe_b64decode(b64.encode("ascii"))
        raw = _xor_obfuscate(obf, key)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("hwid") != hwid:
            return None
        return data
    except Exception:
        return None

def _decode_jwt_exp(token: str) -> Optional[int]:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return None
        pad = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(pad.encode("ascii")).decode("utf-8"))
        exp = payload.get("exp")
        return int(exp) if exp is not None else None
    except Exception:
        return None

def _load_auth_config() -> Dict[str, Any]:
    default_cfg: Dict[str, Any] = {
        "auth_enabled": True,
        "supabase_url": _CORE_SUPABASE_URL,
        "supabase_anon_key": _CORE_SUPABASE_KEY,
        "checkout_monthly_url": "",
        "checkout_yearly_url": "",
        "free_limits": dict(_CORE_FREE_LIMITS),
    }
    for candidate in [AUTH_CONFIG_FILE, os.path.join(APP_DATA_DIR, "auth_config.json")]:
        if os.path.exists(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as cf:
                    loaded = json.load(cf)
                if isinstance(loaded, dict):
                    # Yalnizca odeme linkleri ve URL/key bos degilse al; guvenlik kapatilamaz
                    if loaded.get("checkout_monthly_url"):
                        default_cfg["checkout_monthly_url"] = str(loaded["checkout_monthly_url"])
                    if loaded.get("checkout_yearly_url"):
                        default_cfg["checkout_yearly_url"] = str(loaded["checkout_yearly_url"])
                    if str(loaded.get("supabase_url") or "").strip():
                        default_cfg["supabase_url"] = str(loaded["supabase_url"]).strip().rstrip("/")
                    if str(loaded.get("supabase_anon_key") or "").strip():
                        default_cfg["supabase_anon_key"] = str(loaded["supabase_anon_key"]).strip()
            except Exception:
                pass
    # Cekirdek sinirlamalar her zaman zorunlu
    default_cfg["auth_enabled"] = True
    default_cfg["free_limits"] = dict(_CORE_FREE_LIMITS)
    return default_cfg

def _load_auth_session() -> Dict[str, Any]:
    if os.path.exists(_LEGACY_SESSION_FILE):
        try:
            os.remove(_LEGACY_SESSION_FILE)
        except Exception:
            pass
    if os.path.exists(AUTH_SESSION_FILE):
        try:
            with open(AUTH_SESSION_FILE, "r", encoding="utf-8") as sf:
                sealed = sf.read()
            data = _unseal_session(sealed)
            if isinstance(data, dict):
                return data
            # Kurcalanmis veya baska cihazdan kopyalanmis oturumu sil
            os.remove(AUTH_SESSION_FILE)
        except Exception:
            pass
    return {}

def _save_auth_session(data: Dict[str, Any]) -> None:
    try:
        sealed = _seal_session(data)
        with open(AUTH_SESSION_FILE, "w", encoding="utf-8") as sf:
            sf.write(sealed)
    except Exception:
        pass

def _clear_auth_session() -> None:
    for p in (AUTH_SESSION_FILE, _LEGACY_SESSION_FILE):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass

def _supabase_request(method: str, path: str, payload: Optional[Dict[str, Any]] = None, access_token: Optional[str] = None) -> Tuple[int, Any]:
    cfg = _load_auth_config()
    base_url = str(cfg.get("supabase_url") or "").strip().rstrip("/")
    anon_key = str(cfg.get("supabase_anon_key") or "").strip()
    if not base_url or not anon_key:
        raise ValueError("Supabase Project URL henüz ayarlanmamış.")
    url = f"{base_url}{path}"
    headers = {
        "apikey": anon_key,
        "Content-Type": "application/json",
        "User-Agent": "DistortedStudio/2.1",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    import socket, ssl
    # Android/Pydroid IPv6 zaman asimini onlemek icin IPv4 zorla
    orig_getaddrinfo = socket.getaddrinfo
    def _ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
    ctx = None
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    try:
        socket.getaddrinfo = _ipv4_only
        with urllib.request.urlopen(req, timeout=4.0, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            err_data = json.loads(raw)
        except Exception:
            err_data = {"error_description": raw or str(e)}
        return e.code, err_data
    except urllib.error.URLError as e:
        if "CERTIFICATE_VERIFY_FAILED" in str(e.reason):
            try:
                unverified = ssl._create_unverified_context()
                with urllib.request.urlopen(req, timeout=4.0, context=unverified) as resp2:
                    raw2 = resp2.read().decode("utf-8", errors="replace")
                    return resp2.status, (json.loads(raw2) if raw2 else {})
            except urllib.error.HTTPError as e2:
                raw2 = e2.read().decode("utf-8", errors="replace")
                try:
                    err2 = json.loads(raw2)
                except Exception:
                    err2 = {"error_description": raw2 or str(e2)}
                return e2.code, err2
            except Exception as e3:
                raise ValueError(f"Supabase bağlantı hatası: {e3}")
        raise ValueError(f"Supabase bağlantı hatası: {e.reason}")
    finally:
        socket.getaddrinfo = orig_getaddrinfo

def _verify_user_token(access_token: str) -> Optional[str]:
    status, data = _supabase_request("GET", "/auth/v1/user", access_token=access_token)
    if status == 200 and isinstance(data, dict) and data.get("id"):
        return str(data["id"])
    return None

def _fetch_user_plan(user_id: str, access_token: str) -> str:
    if not user_id or not access_token:
        return "free"
    status, data = _supabase_request(
        "GET",
        f"/rest/v1/user_plans?user_id=eq.{urllib.parse.quote(user_id)}&select=plan,expires_at",
        access_token=access_token,
    )
    if status == 200 and isinstance(data, list) and data:
        row = data[0]
        plan = str(row.get("plan") or "free")
        exp = row.get("expires_at")
        if exp and plan in ("pro_monthly", "pro_yearly"):
            try:
                exp_dt = datetime.fromisoformat(str(exp).replace("Z", "+00:00"))
                if exp_dt < datetime.now(timezone.utc):
                    return "free"
            except Exception:
                pass
        return plan if plan in ("free", "pro_monthly", "pro_yearly") else "free"
    return "free"

def _get_auth_status(refresh: bool = False) -> Dict[str, Any]:
    cfg = _load_auth_config()
    configured = bool(str(cfg.get("supabase_url") or "").strip() and str(cfg.get("supabase_anon_key") or "").strip())
    sess = _load_auth_session()
    access_token = str(sess.get("access_token") or "")
    user_id = str(sess.get("user_id") or "")
    email = str(sess.get("email") or "")
    plan = str(sess.get("plan") or "free")
    verified_at = int(sess.get("verified_at") or 0)
    logged_in = bool(access_token and user_id)

    # JWT suresi dolmussa veya cevrimdisi tolerans suresi astiysa canli dogrulama zorunlu
    jwt_exp = _decode_jwt_exp(access_token) if logged_in else None
    now_ts = int(time.time())
    needs_online_check = refresh or (logged_in and (now_ts - verified_at > _MAX_OFFLINE_GRACE_SEC))

    if needs_online_check and configured and logged_in:
        try:
            verified_uid = _verify_user_token(access_token)
            if not verified_uid or verified_uid != user_id:
                _clear_auth_session()
                logged_in = False
                plan = "free"
                email = ""
            else:
                plan = _fetch_user_plan(user_id, access_token)
                sess["plan"] = plan
                sess["verified_at"] = now_ts
                _save_auth_session(sess)
        except Exception:
            # Cevrimdisi ise yalnizca 24 saatlik tolerans icinde Pro korunur
            if now_ts - verified_at > _MAX_OFFLINE_GRACE_SEC:
                plan = "free"

    is_pro = logged_in and (plan in ("pro_monthly", "pro_yearly"))
    enforce_limits = not is_pro
    return {
        "auth_enabled": True,
        "configured": configured,
        "logged_in": logged_in,
        "email": email,
        "plan": plan if is_pro else "free",
        "is_pro": is_pro,
        "enforce_limits": enforce_limits,
        "free_limits": dict(_CORE_FREE_LIMITS),
        "checkout_monthly_url": str(cfg.get("checkout_monthly_url") or ""),
        "checkout_yearly_url": str(cfg.get("checkout_yearly_url") or ""),
    }

UPDATE_STATE = {
    "checked": False,
    "engine_version": APP_VERSION,
    "ui_version": str(_LOCAL_META.get("ui_version", APP_VERSION)),
    "latest_engine_version": APP_VERSION,
    "latest_ui_version": str(_LOCAL_META.get("ui_version", APP_VERSION)),
    "ui_updated": False,
    "engine_update_available": False,
    "installer_url": str(_LOCAL_META.get("installer_url", "")),
    "release_notes": str(_LOCAL_META.get("release_notes", "")),
}

def _parse_ver(v: str):
    parts = []
    for p in str(v or "0").strip().lstrip("vV").split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])

def _get_active_ui_version() -> str:
    if os.path.exists(CACHED_HTML) and os.path.exists(UI_VER_FILE):
        try:
            with open(UI_VER_FILE, "r", encoding="utf-8") as f:
                cached_v = f.read().strip()
            if _parse_ver(cached_v) >= _parse_ver(str(_LOCAL_META.get("ui_version", APP_VERSION))):
                return cached_v
        except Exception:
            pass
    return str(_LOCAL_META.get("ui_version", APP_VERSION))

def check_cloud_updates() -> Dict[str, Any]:
    manifest_url = str(_LOCAL_META.get("manifest_url", "")).strip()
    cfg_path = os.path.join(APP_DATA_DIR, "update_config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as cf:
                manifest_url = str(json.load(cf).get("manifest_url") or manifest_url)
        except Exception:
            pass
    if not manifest_url:
        UPDATE_STATE["checked"] = True
        return UPDATE_STATE
    try:
        req = urllib.request.Request(manifest_url, headers={"User-Agent": "DistortedStudio/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            remote = json.loads(resp.read().decode("utf-8"))
        remote_ui_v = str(remote.get("ui_version", "")).strip()
        remote_eng_v = str(remote.get("engine_version", "")).strip()
        ui_url = str(remote.get("ui_url") or _LOCAL_META.get("ui_url") or "").strip()
        cur_ui_v = _get_active_ui_version()
        if remote_ui_v and ui_url and _parse_ver(remote_ui_v) > _parse_ver(cur_ui_v):
            ui_req = urllib.request.Request(ui_url, headers={"User-Agent": "DistortedStudio/1.0"})
            with urllib.request.urlopen(ui_req, timeout=8.0) as uresp:
                html_text = uresp.read().decode("utf-8")
            if "Distorted Studio" in html_text and "<html" in html_text.lower():
                os.makedirs(UI_CACHE_DIR, exist_ok=True)
                with open(CACHED_HTML, "w", encoding="utf-8") as hf:
                    hf.write(html_text)
                with open(UI_VER_FILE, "w", encoding="utf-8") as vf:
                    vf.write(remote_ui_v)
                UPDATE_STATE["ui_version"] = remote_ui_v
                UPDATE_STATE["latest_ui_version"] = remote_ui_v
                UPDATE_STATE["ui_updated"] = True
        if remote_eng_v and _parse_ver(remote_eng_v) > _parse_ver(APP_VERSION):
            UPDATE_STATE["latest_engine_version"] = remote_eng_v
            UPDATE_STATE["engine_update_available"] = True
            if remote.get("installer_url"):
                UPDATE_STATE["installer_url"] = str(remote["installer_url"])
            if remote.get("release_notes"):
                UPDATE_STATE["release_notes"] = str(remote["release_notes"])
    except Exception:
        pass
    UPDATE_STATE["checked"] = True
    return UPDATE_STATE



@dataclass
class MixRequest:
    session_id: str
    genre: str = "trap"
    workflow_mode: str = "mix_master"
    output_mode: str = "streaming_master"
    vocal_mode: bool = True
    codec_aware: bool = True
    mp3_bitrate: int = 320
    anti_fatigue_budget: float = 0.45
    beat_tape_mode: str = "unique"
    immersive_amount: float = 0.55
    analog_character: str = "console"
    reinforce_weak_samples: bool = True
    hit_level_automation: bool = True
    auto_tune_kick: bool = True
    loop_ready_export: bool = False
    spatial_audio: bool = False
    arrangement_level: int = 4
    platform: str = "beat_store"
    manual_bpm: Optional[float] = None
    manual_key: Optional[str] = None
    locked_stems: List[str] = field(default_factory=list)
    reference_match_amount: float = 0.45
    vocal_settings: Dict[str, Any] = field(default_factory=dict)
    chain_order: List[str] = field(default_factory=lambda: ["eq", "glue", "tape", "clipper", "limiter"])
    custom_eq_gains: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    enable_808_fixer: bool = True
    enable_sub_synth: bool = True
    enable_z_depth: bool = True
    enable_drum_resynth: bool = True
    export_atmos_adm: bool = False
    daw_signal_mode: str = "dry"
    soothe_amount: float = 0.45
    tonal_balance_amount: float = 0.45
    console_profile: str = "ssl_4000"
    stem_roles: Dict[str, str] = field(default_factory=dict)
    stem_sends: Dict[str, Dict[str, float]] = field(default_factory=dict)
    aux_characters: Dict[str, str] = field(default_factory=dict)
    bus_states: Dict[str, Dict[str, bool]] = field(default_factory=dict)
    stem_gains: Dict[str, float] = field(default_factory=dict)
    stem_pans: Dict[str, float] = field(default_factory=dict)
    stem_timeline: Dict[str, Dict[str, float]] = field(default_factory=dict)
    label_delivery_pack: bool = False
    vinyl_elliptical: bool = False
    macros: Dict[str, float] = field(
        default_factory=lambda: {
            "punch": 0.5,
            "warmth": 0.5,
            "brightness": 0.5,
            "width": 0.5,
            "loudness": 0.5,
            "808_aggression": 0.5,
        }
    )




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
    import re as _re
    m = message.lower()
    macros = dict(current_macros)
    stem_gains = dict(current_stem_gains)
    actions: List[str] = []

    def clamp01(v: float) -> float:
        return round(max(0.0, min(1.0, v)), 2)

    boost_pat = _re.compile(r"(?:\baz\s+gel|\baz\s+kal|sönük|zayıf|güçsüz|duyulmu|duyulmaz|eksik|yetersiz|yükselt|artır|arttır|aç\b|öne\s+çıkar|öne\s+al|parlat|canlandır|daha\s+sert|daha\s+güçlü|daha\s+fazla|daha\s+yüksek)")
    cut_pat = _re.compile(r"(?:\bkıs|azalt|düşür|indir|geri\s+çek|fazla\s+gel|çok\s+fazla|boğuk|patl|batıyor|baskın)")

    wants_boost = bool(boost_pat.search(m))
    wants_cut = bool(cut_pat.search(m)) and not wants_boost
    phone_speaker = any(k in m for k in ["telefon", "hoparlör", "duyulmaz", "duyulmu"])

    if any(k in m for k in ["808", "sub", "bas", "bass"]):
        if wants_cut:
            macros["808_aggression"] = clamp01(macros.get("808_aggression", 0.5) - 0.18)
            stem_gains["808"] = round(stem_gains.get("808", 0.0) - 2.0, 1)
            stem_gains["bass"] = round(stem_gains.get("bass", 0.0) - 2.0, 1)
            actions.append("808/Bas seviyesi -2.0 dB kısıldı")
        else:
            boost_db = 2.4 if phone_speaker else 2.0
            macros["808_aggression"] = clamp01(macros.get("808_aggression", 0.5) + (0.24 if phone_speaker else 0.18))
            if phone_speaker:
                macros["warmth"] = clamp01(macros.get("warmth", 0.5) + 0.14)
            stem_gains["808"] = round(stem_gains.get("808", 0.0) + boost_db, 1)
            stem_gains["bass"] = round(stem_gains.get("bass", 0.0) + boost_db, 1)
            if phone_speaker:
                actions.append(f"808/Bas +{boost_db} dB açıldı ve telefon hoparlöründe duyulması için üst harmonikler (150–800 Hz) güçlendirildi")
            else:
                actions.append(f"808/Bas seviyesi +{boost_db} dB açıldı ve sub doygunluğu artırıldı")

    if any(k in m for k in ["kick", "vuruş", "punch"]):
        if wants_cut:
            macros["punch"] = clamp01(macros.get("punch", 0.5) - 0.18)
            stem_gains["kick"] = round(stem_gains.get("kick", 0.0) - 1.5, 1)
            actions.append("Kick/Punch şiddeti azaltıldı (-1.5 dB)")
        else:
            macros["punch"] = clamp01(macros.get("punch", 0.5) + 0.20)
            stem_gains["kick"] = round(stem_gains.get("kick", 0.0) + 1.8, 1)
            actions.append("Kick gövdesi +1.8 dB öne çıkarıldı ve transient punch artırıldı")

    if any(k in m for k in ["hat", "hi-hat", "hihat", "tiz", "parlak", "sibilans", "kulak tırmala"]):
        if wants_cut or any(k in m for k in ["sert", "batıyor", "kulak tırmala"]):
            macros["brightness"] = clamp01(macros.get("brightness", 0.5) - 0.20)
            stem_gains["hihat"] = round(stem_gains.get("hihat", 0.0) - 2.0, 1)
            actions.append("Tiz parlaklık yumuşatıldı ve hi-hat seviyesi -2.0 dB kısıldı")
        else:
            macros["brightness"] = clamp01(macros.get("brightness", 0.5) + 0.18)
            stem_gains["hihat"] = round(stem_gains.get("hihat", 0.0) + 1.5, 1)
            actions.append("Üst frekans açıklığı ve hi-hat parlaklığı artırıldı")

    if any(k in m for k in ["snare", "clap", "trampet"]):
        if wants_cut:
            stem_gains["snare"] = round(stem_gains.get("snare", 0.0) - 1.5, 1)
            actions.append("Snare/Clap seviyesi -1.5 dB geri çekildi")
        else:
            stem_gains["snare"] = round(stem_gains.get("snare", 0.0) + 1.8, 1)
            actions.append("Snare/Clap +1.8 dB öne çıkarıldı")

    if any(k in m for k in ["vokal", "vocal", "sesi", "söz"]):
        if wants_cut:
            stem_gains["vocal"] = round(stem_gains.get("vocal", 0.0) - 1.5, 1)
            actions.append("Vokal seviyesi -1.5 dB geri çekildi")
        else:
            stem_gains["vocal"] = round(stem_gains.get("vocal", 0.0) + 2.0, 1)
            actions.append("Vokal +2.0 dB öne çıkarıldı")

    if any(k in m for k in ["geniş", "stereo", "dar", "alan", "uzay"]):
        if any(k in m for k in ["daralt", "dar", "mono"]) or wants_cut:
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

    if any(k in m for k in ["genel ses", "ses seviyesi", "lufs", "sessiz"]):
        if wants_cut:
            macros["loudness"] = clamp01(macros.get("loudness", 0.5) - 0.18)
            actions.append("Master loudness baskısı gevşetildi")
        else:
            macros["loudness"] = clamp01(macros.get("loudness", 0.5) + 0.18)
            actions.append("Master loudness artırıldı")

    if any(k in m for k in ["melodi", "sample", "synth", "piyano", "gitar"]):
        if wants_cut:
            stem_gains["melody"] = round(stem_gains.get("melody", 0.0) - 1.8, 1)
            actions.append("Melodi/Sample grubu -1.8 dB geri çekildi")
        else:
            stem_gains["melody"] = round(stem_gains.get("melody", 0.0) + 1.5, 1)
            actions.append("Melodi/Sample grubu +1.5 dB öne alındı")

    if not actions:
        macros["punch"] = clamp01(macros.get("punch", 0.5) + 0.08)
        macros["brightness"] = clamp01(macros.get("brightness", 0.5) + 0.08)
        actions.append("Genel netlik ve punch dengesi iyileştirildi")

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
    allow_wav_24bit: bool = True,
    label_delivery_files: Optional[List[Tuple[str, str]]] = None,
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
        if allow_wav_24bit:
            zf.write(master_24_path, os.path.basename(master_24_path))
        if os.path.exists(hook_15s_path):
            zf.write(hook_15s_path, os.path.basename(hook_15s_path))
        if has_mp3:
            zf.write(mp3_path, os.path.basename(mp3_path))
        else:
            zf.writestr(
                "MP3_BILGI.txt",
                f"Bu cihazda ffmpeg bulunmadigi icin {mp3_bitrate} kbps MP3 kodlamasi atlandi.\n",
            )
        if allow_wav_24bit:
            for sp, arc in stem_files:
                zf.write(sp, arc)
            for lp, larc in (label_delivery_files or []):
                if os.path.exists(lp):
                    zf.write(lp, larc)
        else:
            zf.writestr(
                "PRO_PLANA_GEC.txt",
                "Ücretsiz planda 128 kbps MP3 ve 15sn Hook önizleme dahildir. 24-bit Master WAV ve mixli stemler için Pro plana geçebilirsiniz.\n",
            )
        zf.write(report_path, "mix_raporu.txt")

    return bundle_path, has_mp3


def _cleanup_expired_sessions(max_age_sec: int = 86400) -> None:
    global _LAST_TTL_CLEANUP
    now = time.time()
    if now - _LAST_TTL_CLEANUP < 600:
        return
    _LAST_TTL_CLEANUP = now
    try:
        import shutil
        if os.path.isdir(WORK_DIR):
            for entry in os.listdir(WORK_DIR):
                ep = os.path.join(WORK_DIR, entry)
                if os.path.isdir(ep) and (now - os.path.getmtime(ep)) > max_age_sec:
                    shutil.rmtree(ep, ignore_errors=True)
    except Exception:
        pass


def _phase_vocoder_stretch(audio: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Pitch-preserving STFT phase vocoder time-stretch (rate = target_bpm / source_bpm; >1 speeds up/shortens, <1 slows down/lengthens)."""
    rate = float(max(0.5, min(2.0, rate)))
    if abs(rate - 1.0) < 1e-4 or audio is None or len(audio) < n_fft:
        return audio
    was_1d = (audio.ndim == 1)
    arr = audio[:, None] if was_1d else audio
    n_samples, n_ch = arr.shape
    win = np.hanning(n_fft).astype(np.float64)
    omega = 2.0 * np.pi * np.arange(n_fft // 2 + 1) * hop / n_fft

    out_channels = []
    for ch in range(n_ch):
        x = arr[:, ch].astype(np.float64, copy=False)
        # Pad start/end for clean framing
        pad = n_fft
        xp = np.pad(x, (pad, pad), mode="constant")
        n_frames = 1 + (len(xp) - n_fft) // hop
        if n_frames < 2:
            out_channels.append(x)
            continue
        frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:n_frames]
        stft = np.fft.rfft(frames * win, axis=1)

        time_steps = np.arange(0.0, n_frames - 1, rate)
        n_out_frames = len(time_steps)
        out_len = (n_out_frames - 1) * hop + n_fft
        y = np.zeros(out_len, dtype=np.float64)
        norm = np.zeros(out_len, dtype=np.float64)

        phase_acc = np.angle(stft[0])
        for idx, t in enumerate(time_steps):
            t0 = int(np.floor(t))
            t1 = min(t0 + 1, n_frames - 1)
            frac = t - t0
            s0, s1 = stft[t0], stft[t1]
            mag = (1.0 - frac) * np.abs(s0) + frac * np.abs(s1)
            dp = np.angle(s1) - np.angle(s0) - omega
            dp = dp - 2.0 * np.pi * np.round(dp / (2.0 * np.pi))
            true_freq = omega + dp
            if idx > 0:
                phase_acc = phase_acc + true_freq
            spec = mag * np.exp(1j * phase_acc)
            frame_out = np.fft.irfft(spec, n=n_fft) * win
            pos = idx * hop
            y[pos:pos + n_fft] += frame_out
            norm[pos:pos + n_fft] += win * win

        nz = norm > 1e-8
        y[nz] /= norm[nz]
        # Trim padding scaled by 1/rate
        trim_start = int(round(pad / rate))
        expected_len = max(1, int(round(n_samples / rate)))
        y = y[trim_start:trim_start + expected_len]
        if len(y) < expected_len:
            y = np.pad(y, (0, expected_len - len(y)))
        out_channels.append(y)

    res = np.stack(out_channels, axis=1) if not was_1d else out_channels[0]
    return res.astype(audio.dtype, copy=False)


def _get_session(session_id: str) -> Dict[str, object]:
    _cleanup_expired_sessions()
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



_NOTE_MAP = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}

def _apply_manual_analysis_override(analysis: Any, work_stems: List[AudioStem], manual_bpm: Optional[float], manual_key: Optional[str]) -> None:
    if manual_bpm is not None:
        try:
            b = float(manual_bpm)
            if 40.0 <= b <= 250.0:
                analysis.bpm = round(b, 2)
                if work_stems:
                    dur = work_stems[0].audio.shape[1] / float(work_stems[0].sr)
                    beat_dur = 60.0 / analysis.bpm
                    analysis.beat_grid_sec = [round(float(t), 4) for t in np.arange(0.0, dur, beat_dur)]
        except Exception:
            pass
    if manual_key:
        parts = str(manual_key).strip().split()
        if parts:
            root_str = parts[0].upper()
            is_min = (len(parts) > 1 and "maj" not in parts[1].lower()) or ("m" in parts[0].lower() and "#" not in parts[0].lower())
            if len(parts) > 1:
                is_min = "min" in parts[1].lower()
            if root_str in _NOTE_MAP:
                analysis.key_root_idx = _NOTE_MAP[root_str]
                analysis.is_minor = is_min
                note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
                analysis.key = f"{note_names[analysis.key_root_idx]} {'minor' if is_min else 'major'}"
                stem_808 = next((s for s in work_stems if not s.diagnostics.is_empty and s.role in {"808", "bass"}), None)
                if stem_808 is not None:
                    from dsp.musical_analysis import detect_808_pitch
                    hz, note, in_key, glide = detect_808_pitch(stem_808, analysis.key_root_idx, analysis.is_minor)
                    analysis.pitch_808_hz = hz
                    analysis.pitch_808_note = note
                    analysis.pitch_808_in_key = in_key
                    analysis.has_808_glide = glide

def _run_automix(req: MixRequest) -> Dict[str, Any]:
    _tamper = detect_debugger_or_tamper()
    if _tamper and PRODUCTION_STRICT:
        raise ValueError("Güvenlik ihlali: Çalışma zamanı hata ayıklayıcı/kurcalama tespit edildi.")
    sess = _get_session(req.session_id)
    raw_stems: List[AudioStem] = sess.get("stems", [])  # type: ignore
    if not raw_stems:
        raise ValueError("Önce stem dosyalarını yükleyin.")
    auth_st = _get_auth_status(refresh=False)
    allow_wav_24bit = True
    if auth_st.get("enforce_limits"):
        limits = auth_st.get("free_limits") or {}
        max_stems = int(limits.get("max_stems", 4))
        if len(raw_stems) > max_stems:
            raise ValueError(f"Ücretsiz planda en fazla {max_stems} stem işlenebilir. Sınırsız stem için Pro plana geçin.")
        if not limits.get("allow_mp3_320", False):
            req.mp3_bitrate = 128
        if not limits.get("allow_ai_arrange", False):
            req.arrangement_level = min(int(req.arrangement_level), 2)
        allow_wav_24bit = bool(limits.get("allow_wav_24bit", False))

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
    _apply_manual_analysis_override(analysis, work_stems, req.manual_bpm, req.manual_key)
    prof = GENRE_PROFILES.get(req.genre, GENRE_PROFILES["trap"])
    sr = work_stems[0].sr
    if req.stem_roles:
        for _st_r in work_stems:
            if _st_r.name in req.stem_roles and str(req.stem_roles[_st_r.name]).strip():
                _st_r.role = str(req.stem_roles[_st_r.name]).strip()
    promote_single_beat_stem(work_stems)
    if req.stem_timeline:
        apply_stem_timeline_offsets(work_stems, req.stem_timeline, sr)
    vocal_info = analyze_vocal_presence(work_stems)

    # Ham (Before) ses toplami: Loudness-matched A/B kiyaslama icin
    min_len_raw = min(s.audio.shape[1] for s in work_stems)
    raw_sum = np.zeros((2, min_len_raw), dtype=np.float64)
    for _rs in work_stems:
        if not _rs.diagnostics.is_empty:
            raw_sum += _rs.audio[:, :min_len_raw]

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
    if vocal_info.get("has_vocal_recording"):
        _va_amt = float((req.vocal_settings or {}).get("vocal_align_takes", 0.75))
        if _va_amt > 0.02:
            for _vn in align_vocal_stacks_vocalign(work_stems, vocal_info.get("vocal_stems", []), sr, amount=_va_amt):
                if work_stems:
                    work_stems[0].decision_log.append(_vn)
            for _dtw_n in align_vocal_dtw_fine(work_stems, vocal_info.get("vocal_stems", []), sr, amount=_va_amt):
                if work_stems:
                    work_stems[0].decision_log.append(_dtw_n)
        auto_comp_double_vocals(work_stems, sr)
        if bool((req.vocal_settings or {}).get("vocal_beat_drop", False)):
            for _bdn in apply_vocal_punchline_beat_drop(work_stems, vocal_info.get("vocal_stems", []), analysis, sr):
                if work_stems:
                    work_stems[0].decision_log.append(_bdn)
    _chord_tl = []
    if vocal_info.get("has_vocal_recording"):
        _beat_ref = next((s for s in work_stems if s.role == "beat" and not s.diagnostics.is_empty), None) or next((s for s in work_stems if s.role in ("melody", "piano", "keys", "synth") and not s.diagnostics.is_empty), None)
        if _beat_ref is not None:
            _chord_tl = track_beat_chord_progression(_beat_ref.audio, sr, bpm=analysis.bpm)
    _voc_cfg = dict(req.vocal_settings or {})
    if _chord_tl:
        _voc_cfg["chord_timeline"] = _chord_tl

    for st in work_stems:
        if st.name in vocal_info.get("vocal_stems", []):
            _np_amt = float((req.vocal_settings or {}).get("vocal_noise_print", 0.35))
            if _np_amt > 0.02:
                apply_spectral_noise_print(st, strength=_np_amt)
            if bool((req.vocal_settings or {}).get("vocal_strip_silence", True)):
                apply_strip_silence_zero_click(st)
            apply_vocal_arrangement_fx(st, analysis, vocal_settings=_voc_cfg)
            if float(_voc_cfg.get("vocal_debleed", 0.0)) > 0.03 and "beat_ref_audio" not in _voc_cfg:
                _non_voc = [b for b in work_stems if b.role not in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib") and not b.diagnostics.is_empty]
                if _non_voc:
                    _m_len = min(b.audio.shape[1] for b in _non_voc)
                    _b_sum = np.zeros((2, _m_len), dtype=np.float64)
                    for _nb in _non_voc:
                        _b_sum += _nb.audio[:, :_m_len]
                    _voc_cfg["beat_ref_audio"] = _b_sum
            process_vocal_recording_chain(st, bpm=analysis.bpm, key_str=analysis.key, vocal_settings=_voc_cfg)
        if req.stem_roles and st.name in req.stem_roles:
            st.role = str(req.stem_roles[st.name])
        if st.name == hero_info.get("hero_stem"):
            continue
        if req.workflow_mode == "daw_bridge" and req.daw_signal_mode == "wet":
            continue
        process_channel_by_role(st, bpm=analysis.bpm, macros=req.macros, genre=req.genre)

    if vocal_info.get("has_vocal_recording") and bool((req.vocal_settings or {}).get("vocal_bus_glue", True)):
        for _vbn in process_master_vocal_bus(work_stems, vocal_info.get("vocal_stems", []), sr, warmth=float(req.macros.get("warmth", 0.5))):
            if work_stems:
                work_stems[0].decision_log.append(_vbn)

    kick = next((s for s in work_stems if s.role == "kick" and not s.diagnostics.is_empty), None)
    sub808 = next((s for s in work_stems if s.role == "808" and not s.diagnostics.is_empty), None)
    if req.enable_drum_resynth:
        for _dr_log in resynthesize_drums_and_808(work_stems, analysis, enable=True, amount=0.58):
            if work_stems:
                work_stems[0].decision_log.append(_dr_log)
    if kick is not None:
        tune_kick_to_808(kick, sub808, analysis.pitch_808_hz, auto_tune=req.auto_tune_kick)
        phase_rotation_symmetry(kick)
        if req.enable_sub_synth:
            synthesize_sub_octave_body(kick, key_str=analysis.key, amount=0.22)
    if sub808 is not None:
        fix_out_of_key_808(sub808, key_str=analysis.key, enable=req.enable_808_fixer)
        phase_rotation_symmetry(sub808)
        process_808_note_by_note(sub808)
        oversampled_band_saturation(sub808)
        apply_missing_fundamental(sub808)
        if req.enable_sub_synth:
            synthesize_sub_octave_body(sub808, key_str=analysis.key, amount=0.28)
    baked_fx_map: Dict[str, Dict[str, bool]] = {}
    for st in work_stems:
        detect_lossy_source(st)
        baked_fx_map[st.name] = detect_baked_fx(st)
        manage_noise_floor(st, req.genre, is_hero=(st.name == hero_info.get("hero_stem")))
        if st.role in {"melody", "pad"}:
            detect_and_duck_melody_bass_clash(st, analysis.pitch_808_hz)
        key_aware_resonance_check(st, analysis)
        if st.role != "beat":
            layer_or_reinforce_weak_sample(st, analysis, enable_reinforce=req.reinforce_weak_samples)
            if req.hit_level_automation:
                apply_hit_level_automation(st, amount=0.55)
    align_kick_808(kick, sub808, bpm=analysis.bpm)
    for _note in sub_sample_phase_lock(work_stems, sr):
        if work_stems:
            work_stems[0].decision_log.append(_note)
    for _note in sub_harmonic_phase_lock(work_stems, sr):
        if work_stems:
            work_stems[0].decision_log.append(_note)
    for _st in work_stems:
        if not _st.locked and not _st.diagnostics.is_empty and _st.role in ('kick', 'snare', '808', 'bass'):
            _st.audio = transient_sustain_split_process(_st.audio, sr, transient_punch=0.22, sustain_warmth=0.20)

    for _note in vocal_air_pocket_carve(work_stems, sr):
        if work_stems:
            work_stems[0].decision_log.append(_note)
    if vocal_info.get("has_vocal_recording"):
        _pocket_depth = float((req.vocal_settings or {}).get("vocal_pocket", 0.55))
        for _pnote in carve_dynamic_vocal_pocket_on_stems(work_stems, vocal_info.get("vocal_stems", []), sr, depth=_pocket_depth):
            if work_stems:
                work_stems[0].decision_log.append(_pnote)
        for _ts_note in apply_32band_spectral_trackspacer(work_stems, vocal_info.get("vocal_stems", []), sr, depth=_pocket_depth):
            if work_stems:
                work_stems[0].decision_log.append(_ts_note)
    matrix = compute_masking_matrix(work_stems)
    demask_logs = apply_dynamic_demasking(work_stems, matrix)
    spatial_logs = process_spatial_stage(
        work_stems, genre_width_mult=float(prof["width_mult"]), macro_width=float(req.macros.get("width", 0.5))
    )
    if req.stem_pans:
        for _st_p in work_stems:
            if _st_p.locked or _st_p.diagnostics.is_empty:
                continue
            _p_val = float(req.stem_pans.get(_st_p.name, 0.0))
            if abs(_p_val) >= 0.02:
                _p_val = float(np.clip(_p_val, -0.85, 0.85))
                _theta = (_p_val + 1.0) * (np.pi * 0.25)
                _lg = float(np.cos(_theta) * np.sqrt(2.0))
                _rg = float(np.sin(_theta) * np.sqrt(2.0))
                _st_p.audio = np.vstack([_st_p.audio[0] * _lg, _st_p.audio[1] * _rg])
                _st_p.decision_log.append(f"Konsol Pan: {'Sağ' if _p_val > 0 else 'Sol'} %{int(abs(_p_val)*100)}")
    spatial_logs.extend(apply_adlib_auto_pan_throw(work_stems, sr))
    if req.enable_z_depth:
        spatial_logs.extend(apply_z_axis_depth_staging(work_stems, sr))
    shape_profiles, shape_logs, shape_clarity = resolve_shape_collisions(work_stems)
    buses, bus_logs, bus_telemetry = process_buses_and_aux(
        work_stems,
        bpm=analysis.bpm,
        genre=req.genre,
        macros=req.macros,
        stem_sends=req.stem_sends,
        aux_characters=req.aux_characters,
        bus_states=req.bus_states,
        baked_fx_map=baked_fx_map,
    )
    _bs = req.bus_states or {}
    _soloed = {k for k, v in _bs.items() if k in buses and isinstance(v, dict) and v.get("solo")}
    if _soloed or any(isinstance(v, dict) and v.get("mute") for k, v in _bs.items() if k in buses):
        imm_audio = np.zeros_like(buses["drum"])
        for _bk, _ba in buses.items():
            if _soloed and _bk not in _soloed:
                continue
            if not _soloed and bool((_bs.get(_bk) or {}).get("mute", False)):
                continue
            imm_audio += _ba
        imm_stats, imm_logs = {"mode": "bus_solo_mute"}, [f"Bus M/S aktif ({len(_soloed) or 'mute'} yönlendirme)."]
    else:
        imm_audio, imm_stats, imm_logs = apply_mono_safe_immersive(work_stems, analysis, immersive_amount=req.immersive_amount)
        if not bool((_bs.get("aux_reverb") or {}).get("mute", False)):
            imm_audio = imm_audio + buses["aux_reverb"]
        if not bool((_bs.get("aux_delay") or {}).get("mute", False)):
            imm_audio = imm_audio + buses["aux_delay"]
    combined, _ = apply_section_lighting(imm_audio, sr, analysis)
    automated, auto_logs = apply_section_automation(combined, sr, analysis, vocal_mode=req.vocal_mode)
    _has_vocals = bool(vocal_info.get("has_vocal_recording")) or any(
        s.role in VOCAL_ROLES and not s.diagnostics.is_empty for s in work_stems
    )
    automated, _pm_before_db, _pm_target_db, _pm_log = stage_pre_master_headroom(automated, has_vocals=_has_vocals)
    auto_logs.append(_pm_log)

    auto_ref = select_builtin_reference(work_stems, req.genre)
    ref_logs: List[str] = [f"Dahili referans profili seçildi: {auto_ref['label']}"]
    if sess.get("reference_path"):
        ref_audio, _, _, _ = load_audio_64bit(str(sess["reference_path"]))
        _ref_amt = float(np.clip(req.reference_match_amount, 0.0, 1.0))
        automated, ref_logs = match_reference_track(
            automated, ref_audio, sr, approach_factor=_ref_amt
        )
        automated, _ref_dyn_log = clone_reference_dynamics_and_width(automated, ref_audio, sr, amount=_ref_amt)
        if _ref_dyn_log:
            ref_logs.append(_ref_dyn_log)

    codec_info = {}
    if req.codec_aware:
        automated, codec_info = codec_aware_compensate(automated, sr, bitrate_kbps=req.mp3_bitrate)

    automated, _ = dynamic_subsonic_filter(automated, sr)
    automated, _ = apply_analog_character(
        automated, sr, character=req.analog_character, amount=float(req.macros.get("warmth", 0.5))
    )
    if req.custom_eq_gains and len(req.custom_eq_gains) == 5 and any(abs(float(g)) > 0.15 for g in req.custom_eq_gains):
        from scipy import signal as _sp_sig
        _eq_freqs = [60.0, 250.0, 1000.0, 3500.0, 10000.0]
        for _f0, _gdb in zip(_eq_freqs, req.custom_eq_gains):
            _gdb = float(np.clip(float(_gdb), -9.0, 9.0))
            if abs(_gdb) <= 0.15 or _f0 >= 0.45 * sr:
                continue
            _A = 10.0 ** (_gdb / 40.0)
            _w0 = 2.0 * np.pi * _f0 / float(sr)
            _alpha = np.sin(_w0) / (2.0 * 1.1)
            _b0 = 1.0 + _alpha * _A
            _b1 = -2.0 * np.cos(_w0)
            _b2 = 1.0 - _alpha * _A
            _a0 = 1.0 + _alpha / _A
            _a1 = -2.0 * np.cos(_w0)
            _a2 = 1.0 - _alpha / _A
            _sos_eq = _sp_sig.tf2sos([_b0/_a0, _b1/_a0, _b2/_a0], [1.0, _a1/_a0, _a2/_a0])
            automated = _sp_sig.sosfiltfilt(_sos_eq, automated, axis=1)
    if req.soothe_amount > 0.02:
        automated, _ = apply_dynamic_resonance_suppressor(automated, sr, amount=req.soothe_amount)
    if req.tonal_balance_amount > 0.02:
        automated, _ = apply_perceptual_tonal_balance(automated, sr, amount=req.tonal_balance_amount)
    if req.console_profile and req.console_profile != "clean_digital":
        automated, _ = apply_console_tape_character(automated, sr, profile_id=req.console_profile, amount=0.55)
    _master_bypass = (req.workflow_mode == "mix_only") or bool(((req.bus_states or {}).get("master") or {}).get("bypass", False))
    if _master_bypass:
        mastered = automated.copy()
        master_stats = {
            "lufs_i": round(float(compute_k_weighted_lufs(mastered, sr)), 2),
            "true_peak_db": _pm_target_db,
            "gr_db": 0.0,
            "lra": 6.0,
            "phase_corr": 0.85,
        }
        master_logs = [f"Master Bus Bypass: Yalnızca Mix çıktısı ({_pm_target_db:.1f} dBFS headroom) korundu."]
    else:
        mastered, master_stats, master_logs = master_bus_process(
            automated, sr, genre=req.genre, output_mode=req.output_mode, macros=req.macros
        )
    mastered, _lp8_stats, _lp8_log = apply_linear_phase_multiband_and_8x_limiter(
        mastered, sr, ceiling_db=-1.0, amount=float(req.macros.get("loudness", 0.5))
    )
    if _lp8_log:
        master_logs.append(_lp8_log)
    if isinstance(master_stats, dict) and _lp8_stats:
        master_stats["true_peak_db"] = _lp8_stats.get("true_peak_db", master_stats.get("true_peak_db", -1.0))
    if req.vinyl_elliptical:
        mastered, _vin_log = apply_vinyl_elliptical_protection(mastered, sr)
        if _vin_log:
            master_logs.append(_vin_log)
    if req.chain_order:
        master_logs.append("Modüler Mastering Zinciri Sırası: " + " → ".join(req.chain_order))
    _, punch_guard = multi_stage_loudness_and_punch_guard(
        kick, sub808, buses["drum"], automated, sr, target_lufs=float(prof["target_lufs"])
    )
    multi_codecs = multi_codec_test(mastered, sr)
    harshness = compute_harshness_map(mastered, sr)
    bpm_ambiguity = detect_bpm_ambiguity(analysis.bpm)
    arrangement = build_arrangement_plan(
        work_stems,
        analysis,
        genre=req.genre,
        max_intervention_level=req.arrangement_level,
        platform=req.platform,
        hero_stem_name=hero_info.get("hero_stem"),
    )
    qc = run_quality_control(mastered, sr)
    psy = psychoacoustic_analysis(mastered, sr)
    commercial_score = compute_commercial_readiness_score(master_stats, qc, psy, multi_codecs, target_lufs=float(prof["target_lufs"]))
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

    # Loudness-matched Raw A/B preview
    raw_preview_path = os.path.join(out_dir, f"raw_ab_matched_{req.genre}.wav")
    try:
        target_lufs_ab = float(master_stats.get("integrated_lufs", -14.0))
        raw_lufs = float(compute_k_weighted_lufs(raw_sum, sr))
        gain_ab = 10.0 ** (np.clip(target_lufs_ab - raw_lufs, -24.0, 24.0) / 20.0)
        raw_matched = raw_sum * gain_ab
        pk_ab = float(np.max(np.abs(raw_matched)))
        if pk_ab > 0.96:
            raw_matched = np.tanh(raw_matched * (0.94 / pk_ab)) * 0.96
        save_wav(raw_preview_path, raw_matched, sr, bit_depth=16)
    except Exception:
        save_wav(raw_preview_path, raw_sum, sr, bit_depth=16)
    label_delivery_files: List[Tuple[str, str]] = []
    if req.label_delivery_pack and allow_wav_24bit:
        try:
            _vocal_roles = {"vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib", "vocal", "lead_vocal", "backing_vocal", "adlib"}
            _inst_stems = [s for s in work_stems if not s.diagnostics.is_empty and str(s.role).lower() not in _vocal_roles]
            _voc_stems = [s for s in work_stems if not s.diagnostics.is_empty and str(s.role).lower() in _vocal_roles]
            _tv_stems = [s for s in work_stems if not s.diagnostics.is_empty and str(s.role).lower() not in {"vocal_lead", "vocal", "lead_vocal"}]
            _n_ref = mastered.shape[1]
            def _sum_group(grp):
                acc = np.zeros((2, _n_ref), dtype=np.float64)
                for gs in grp:
                    _gl = min(_n_ref, gs.audio.shape[1])
                    acc[:, :_gl] += gs.audio[:, :_gl]
                _pk = float(np.max(np.abs(acc)))
                if _pk > 0.89:
                    acc *= (0.89 / _pk)
                return acc
            if _inst_stems:
                _p_inst = os.path.join(out_dir, f"Instrumental_24bit_{req.genre}.wav")
                save_wav(_p_inst, _sum_group(_inst_stems), sr, bit_depth=24)
                label_delivery_files.append((_p_inst, f"Label_Delivery/Instrumental_24bit_{req.genre}.wav"))
            if _voc_stems:
                _p_aca = os.path.join(out_dir, f"Acapella_24bit_{req.genre}.wav")
                save_wav(_p_aca, _sum_group(_voc_stems), sr, bit_depth=24)
                label_delivery_files.append((_p_aca, f"Label_Delivery/Acapella_24bit_{req.genre}.wav"))
            if _tv_stems and _voc_stems:
                _p_tv = os.path.join(out_dir, f"TV_Track_Backing_Inst_24bit_{req.genre}.wav")
                save_wav(_p_tv, _sum_group(_tv_stems), sr, bit_depth=24)
                label_delivery_files.append((_p_tv, f"Label_Delivery/TV_Track_Backing_Inst_24bit_{req.genre}.wav"))
            master_logs.append("Plak Şirketi Paketi (Instrumental / Acapella / TV Track 24-bit) ZIP içine eklendi.")
        except Exception:
            pass
    bundle_zip, has_mp3 = _build_export_bundle(
        out_dir=out_dir,
        genre=req.genre,
        output_mode=req.output_mode,
        mp3_bitrate=req.mp3_bitrate,
        work_stems=work_stems,
        master_24_path=master_24,
        hook_15s_path=hook_15s,
        report_txt=_format_mix_report_txt(req, analysis, hero_info, fatigue_before, fatigue_after, groove_info, codec_info, master_stats, qc, work_stems, {"demasking": demask_logs, "spatial": spatial_logs, "buses": bus_logs, "automation": auto_logs, "reference": ref_logs, "master": master_logs}),
        allow_wav_24bit=allow_wav_24bit,
        label_delivery_files=label_delivery_files,
    )
    sess["last_export_path"] = master_24
    sess["last_hook_path"] = hook_15s
    sess["last_bundle_path"] = bundle_zip
    sess["last_raw_path"] = raw_preview_path
    midi_path = os.path.join(out_dir, f"distorted_studio_{req.genre}_{analysis.key.replace(' ', '_')}.mid")
    try:
        with open(midi_path, "wb") as mf:
            mf.write(generate_key_aware_midi_bytes(analysis.bpm, analysis.key))
        sess["last_midi_path"] = midi_path
    except Exception:
        sess["last_midi_path"] = None

    pdf_path = os.path.join(out_dir, f"distorted_studio_certificate_{req.genre}.pdf")
    try:
        with open(pdf_path, "wb") as pf:
            pf.write(generate_mastering_certificate_pdf(req.genre, analysis.bpm, analysis.key, master_stats, qc, commercial_score))
        sess["last_pdf_path"] = pdf_path
    except Exception:
        sess["last_pdf_path"] = None

    markers_path = os.path.join(out_dir, f"distorted_studio_markers_{req.genre}.csv")
    try:
        _sec_list = getattr(analysis, "sections", None) or []
        _csv_lines = ["Marker Name,Start (sec),End (sec),Color"]
        for _idx, _sc in enumerate(_sec_list):
            _lbl = str(getattr(_sc, "label", f"Section_{_idx+1}")).replace(",", " ")
            _st_s = round(float(getattr(_sc, "start_sec", 0.0)), 3)
            _en_s = round(float(getattr(_sc, "end_sec", 0.0)), 3)
            _csv_lines.append(f"{_lbl},{_st_s},{_en_s},#7c5cff")
        with open(markers_path, "w", encoding="utf-8") as cf:
            cf.write("\n".join(_csv_lines) + "\n")
        sess["last_markers_path"] = markers_path
    except Exception:
        sess["last_markers_path"] = None

    atmos_path = os.path.join(out_dir, f"distorted_studio_atmos_714_{req.genre}.wav")
    if req.export_atmos_adm:
        try:
            _adm_bytes = generate_dolby_atmos_adm_bwf(work_stems, sr=sr, genre=req.genre, bpm=analysis.bpm)
            if _adm_bytes:
                with open(atmos_path, "wb") as af:
                    af.write(_adm_bytes)
                sess["last_atmos_path"] = atmos_path
            else:
                sess["last_atmos_path"] = None
        except Exception:
            sess["last_atmos_path"] = None
    else:
        sess["last_atmos_path"] = None

    return {
        "commercial_score": commercial_score,
        "streaming_audit": audit_streaming_platforms(mastered, sr, float(master_stats.get("integrated_lufs", -14.0)), float(master_stats.get("true_peak_dbtp", -1.0))),
        "midi_url": f"/api/export/{req.session_id}?kind=midi",
        "pdf_url": f"/api/export/{req.session_id}?kind=pdf",
        "markers_url": f"/api/export/{req.session_id}?kind=markers",
        "atmos_url": f"/api/export/{req.session_id}?kind=atmos" if sess.get("last_atmos_path") else None,
        "session_id": req.session_id,
        "export_url": f"/api/export/{req.session_id}?kind=master",
        "hook_url": f"/api/export/{req.session_id}?kind=hook",
        "raw_url": f"/api/export/{req.session_id}?kind=raw",
        "bundle_url": f"/api/export/{req.session_id}?kind=bundle",
        "vocal_info": vocal_info,
        "vocal_telemetry": next((getattr(s, "vocal_telemetry", None) for s in work_stems if getattr(s, "vocal_telemetry", None)), {}),
        "sections": [
            {"label": s.label, "start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2)}
            for s in (getattr(analysis, "sections", None) or [])
        ],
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
        "bus_telemetry": {
            **bus_telemetry,
            "master": {
                "label": "Master Bus",
                "fx_list": [f"{prof['label']} Tonal EQ", "3-Bant LR4 Glue", "True-Peak Limiter (-1.0 dBTP)"],
                "contributors": [{"name": k.upper(), "role": "bus", "send_pct": 100, "detail": f"→ Master Bus ({prof['label']})"} for k in ("drum", "bass", "music", "vocal", "aux_reverb", "aux_delay") if bus_telemetry.get(k, {}).get("active")],
                "rms_db": round(float(master_stats.get("lufs_i", -14.0)), 1),
                "peak_db": round(float(master_stats.get("true_peak_db", -1.0)), 1),
                "gr_db": round(float(master_stats.get("gr_db", 1.8)), 2),
                "clipping": bool(float(master_stats.get("true_peak_db", -1.0)) > -0.2),
                "active": True,
                "pre_master_peak_db": _pm_target_db,
                "pre_master_before_db": _pm_before_db,
                "has_vocal_stems": _has_vocals,
            },
        },
        "pre_master_target_db": _pm_target_db,
        "pre_master_before_db": _pm_before_db,
        "has_vocal_stems": _has_vocals,
        "shape_system": {"profiles": shape_profiles, "clarity_score": shape_clarity, "logs": shape_logs},
        "immersive_gate": imm_stats,
        "punch_guard": punch_guard,
        "multi_codec": multi_codecs,
        "harshness_map": harshness,
        "bpm_ambiguity": bpm_ambiguity,
        "arrangement": arrangement,
        "qc": qc,
        "logs": {
            "demasking": demask_logs,
            "spatial": spatial_logs,
            "buses": bus_logs,
            "automation": auto_logs,
            "reference": ref_logs,
            "master": master_logs,
        },
    }


def _parse_multipart(content_type: str, body: bytes) -> Dict[str, Any]:
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default).parsebytes(raw_msg)
    fields: Dict[str, str] = {}
    files: List[Dict[str, Any]] = []
    if msg.is_multipart():
        for part in msg.iter_parts():
            disp = part.get("Content-Disposition", "")
            if not disp:
                continue
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename:
                files.append({"name": name, "filename": filename, "data": payload})
            elif name:
                fields[name] = payload.decode("utf-8", errors="replace")
    return {"fields": fields, "files": files}


class AutoMixHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = 200) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(length) if length > 0 else b""

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/export/"):
            sid = path.split("/api/export/", 1)[1].strip("/")
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            kind = qs.get("kind", ["master"])[0]
            if kind == "master":
                auth_st = _get_auth_status(refresh=False)
                if auth_st.get("enforce_limits") and not (auth_st.get("free_limits") or {}).get("allow_wav_24bit", False):
                    self._send_json({"detail": "24-bit Master WAV indirme yalnızca Pro planda açıktır.", "upgrade_required": True}, status=403)
                    return
            sess = _get_session(sid)
            _kind_map = {
                "bundle": "last_bundle_path",
                "batch": "last_batch_zip",
                "hook": "last_hook_path",
                "raw": "last_raw_path",
                "midi": "last_midi_path",
                "pdf": "last_pdf_path",
                "markers": "last_markers_path",
                "atmos": "last_atmos_path",
            }
            fpath = sess.get(_kind_map.get(kind, "last_export_path"))
            if not fpath or not os.path.exists(str(fpath)):
                self._send_json({"detail": "Henüz dışa aktarılmış mix yok."}, status=404)
                return
            fname = os.path.basename(str(fpath))
            size = os.path.getsize(str(fpath))
            self.send_response(200)
            _ct_map = {"bundle": "application/zip", "batch": "application/zip", "midi": "audio/midi", "pdf": "application/pdf", "markers": "text/csv; charset=utf-8"}
            self.send_header("Content-Type", _ct_map.get(kind, "audio/wav"))
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(str(fpath), "rb") as wf:
                while True:
                    chunk = wf.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return
        if path == "/api/daw/plugin_status":
            self._send_json({
                "count": len(DAW_PLUGIN_BUFFER),
                "live_instances": list(DAW_LIVE_INSTANCES.values()), "channels": [
                    {
                        "id": x["id"],
                        "channel_name": x["channel_name"],
                        "plugin_mode": x["plugin_mode"],
                        "signal_mode": x["signal_mode"],
                        "size_mb": x["size_mb"],
                    }
                    for x in DAW_PLUGIN_BUFFER
                ],
            })
            return
        if path == "/api/daw/scan":
            res = detect_running_daws(APP_DATA_DIR)
            res["plugin_channels"] = [
                {
                    "id": x["id"],
                    "channel_name": x["channel_name"],
                    "plugin_mode": x["plugin_mode"],
                    "signal_mode": x["signal_mode"],
                    "size_mb": x["size_mb"],
                }
                for x in DAW_PLUGIN_BUFFER
            ]
            self._send_json(res)
            return
        if path == "/api/samples/list":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            cat = str(qs.get("category", ["drum"])[0] or "drum").strip().lower()
            cat_map = {
                "drum": "drum", "drums": "drum",
                "instrument": "instrument", "instruments": "instrument",
                "bass808": "bass_808", "bass_808": "bass_808",
                "loops_fx": "loops_fx", "loops": "loops_fx", "fx": "loops_fx",
            }
            sub = cat_map.get(cat, "drum")
            sdir = os.path.join(BASE_DIR, "samples", sub)
            os.makedirs(sdir, exist_ok=True)
            exts = (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif")
            packs = {}
            for root_d, _dirs, files in os.walk(sdir):
                for fn in sorted(files):
                    if fn.lower().endswith(exts):
                        full = os.path.join(root_d, fn)
                        rel = os.path.relpath(full, sdir).replace("\\", "/")
                        pack = rel.split("/")[0] if "/" in rel else "Genel"
                        packs.setdefault(pack, []).append({
                            "name": os.path.splitext(fn)[0],
                            "filename": fn,
                            "relpath": rel,
                            "pack": pack,
                            "category": sub,
                            "url": f"/api/samples/file?category={urllib.parse.quote(sub)}&relpath={urllib.parse.quote(rel)}",
                        })
            items = []
            for p_name, plist in packs.items():
                items.extend(plist)
            self._send_json({"ok": True, "category": sub, "dir": f"samples/{sub}/", "items": items})
            return

        if path == "/api/samples/file":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            cat = str(qs.get("category", ["drum"])[0] or "drum").strip().lower()
            rel = str(qs.get("relpath", [""])[0] or "")
            cat_map = {"drum": "drum", "instrument": "instrument", "bass_808": "bass_808", "loops_fx": "loops_fx"}
            sub = cat_map.get(cat)
            if not sub or not rel:
                self._send_json({"detail": "Geçersiz sample yolu."}, status=400)
                return
            base_d = os.path.realpath(os.path.join(BASE_DIR, "samples", sub))
            target = os.path.realpath(os.path.join(base_d, rel))
            if not target.startswith(base_d + os.sep) or not os.path.isfile(target):
                self._send_json({"detail": "Sample bulunamadı."}, status=404)
                return
            ext = os.path.splitext(target)[1].lower()
            ctype = {
                ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
                ".ogg": "audio/ogg", ".aiff": "audio/aiff", ".aif": "audio/aiff",
            }.get(ext, "application/octet-stream")
            with open(target, "rb") as sf:
                data = sf.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/projects/list":
            pdir = os.path.join(BASE_DIR, "projects")
            os.makedirs(pdir, exist_ok=True)
            items = []
            for fn in sorted(os.listdir(pdir)):
                if fn.lower().endswith(".dsproj"):
                    full = os.path.join(pdir, fn)
                    meta = {}
                    try:
                        with open(full, "r", encoding="utf-8") as pf:
                            meta = json.load(pf)
                    except Exception:
                        meta = {}
                    items.append({
                        "filename": fn,
                        "name": str(meta.get("name") or os.path.splitext(fn)[0]),
                        "bpm": meta.get("bpm", 140),
                        "key": meta.get("key", "C minor"),
                        "channel_count": len(meta.get("channels") or []),
                        "updated_at": int(os.path.getmtime(full)),
                    })
            items.sort(key=lambda x: x["updated_at"], reverse=True)
            self._send_json({"ok": True, "dir": "projects/", "projects": items})
            return

        if path == "/api/neural/download_progress":
            self._send_json(get_download_progress())
            return

        if path == "/api/vst/status":
            self._send_json(load_vst_catalog())
            return

        if path == "/api/neural/status":
            self._send_json(get_neural_status())
            return
        if path == "/api/audio/devices":
            devices = []
            backend = "webaudio"
            try:
                import sounddevice as _sd  # type: ignore
                host_apis = _sd.query_hostapis()
                for idx, d in enumerate(_sd.query_devices()):
                    if int(d.get("max_input_channels", 0)) > 0 or int(d.get("max_output_channels", 0)) > 0:
                        ha_name = host_apis[int(d.get("hostapi", 0))].get("name", "Native") if host_apis else "Native"
                        devices.append({
                            "id": idx,
                            "name": str(d.get("name", f"Device {idx}")),
                            "driver": str(ha_name),
                            "in_ch": int(d.get("max_input_channels", 0)),
                            "out_ch": int(d.get("max_output_channels", 0)),
                            "default_sr": int(d.get("default_samplerate", 48000)),
                        })
                backend = "sounddevice_native"
            except Exception:
                backend = "webaudio_fallback"
            self._send_json({"backend": backend, "devices": devices})
            return
        if path == "/api/update_status":
            self._send_json(UPDATE_STATE)
            return
        if path == "/api/colab/take":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            code = str(qs.get("code", [""])[0]).strip().upper()
            tid = str(qs.get("id", [""])[0]).strip()
            room = COLAB_ROOMS.get(code, {})
            takes = room.get("takes") or []
            take = next((t for t in takes if t.get("id") == tid), None)
            if not take:
                self._send_json({"detail": "Take bulunamadı."}, status=404)
                return
            self._send_json(take)
            return
        if path == "/api/colab/room":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            code = str(qs.get("code", [""])[0]).strip().upper()
            room = COLAB_ROOMS.get(code, {"code": code, "events": [], "members": []})
            safe_room = {k: v for k, v in room.items() if k != "pin"}
            safe_room["has_pin"] = bool(room.get("pin"))
            self._send_json(safe_room)
            return
        if path.startswith(("/api/download/", "/api/export_daw/", "/api/preview/")):
            if not _get_auth_status(refresh=False).get("logged_in"):
                self._send_json({"detail": "Yazılımı kullanmak için lütfen giriş yapın veya ücretsiz üye olun.", "auth_required": True}, status=401)
                return
        if path == "/api/auth/status":
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            do_refresh = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            self._send_json(_get_auth_status(refresh=do_refresh))
            return
        if path == "/" or path == "/index.html":
            html_path = os.path.join(BASE_DIR, "templates", "index.html")
            if not os.path.exists(html_path) and os.path.exists(CACHED_HTML):
                html_path = CACHED_HTML
            if os.path.exists(html_path):
                with open(html_path, "r", encoding="utf-8") as f:
                    self._send_html(f.read())
            else:
                self._send_html("<h1>Distorted Studio Pydroid Server Running</h1>")
            return
        self._send_json({"detail": "Not found"}, status=404)

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/auth/login":
                payload = json.loads(self._read_body().decode("utf-8"))
                email = str(payload.get("email") or "").strip()
                password = str(payload.get("password") or "")
                if not email or not password:
                    self._send_json({"detail": "E-posta ve şifre gerekli."}, status=400)
                    return
                code, res = _supabase_request("POST", "/auth/v1/token?grant_type=password", {"email": email, "password": password})
                if code >= 400 or not res.get("access_token"):
                    msg = res.get("error_description") or res.get("msg") or res.get("message") or "Giriş başarısız. E-posta veya şifreyi kontrol edin."
                    self._send_json({"detail": msg}, status=401)
                    return
                user = res.get("user") or {}
                uid = str(user.get("id") or "")
                tok = str(res.get("access_token") or "")
                plan = _fetch_user_plan(uid, tok)
                _save_auth_session({
                    "access_token": tok,
                    "refresh_token": str(res.get("refresh_token") or ""),
                    "user_id": uid,
                    "email": str(user.get("email") or email),
                    "plan": plan,
                })
                self._send_json(_get_auth_status(refresh=False))
                return

            if path == "/api/auth/register":
                payload = json.loads(self._read_body().decode("utf-8"))
                email = str(payload.get("email") or "").strip()
                password = str(payload.get("password") or "")
                if not email or len(password) < 6:
                    self._send_json({"detail": "Geçerli bir e-posta ve en az 6 karakterli şifre girin."}, status=400)
                    return
                code, res = _supabase_request("POST", "/auth/v1/signup", {"email": email, "password": password})
                if code >= 400:
                    msg = res.get("error_description") or res.get("msg") or res.get("message") or "Kayıt başarısız."
                    self._send_json({"detail": msg}, status=400)
                    return
                tok = str(res.get("access_token") or "")
                user = res.get("user") or {}
                if tok and user.get("id"):
                    uid = str(user.get("id"))
                    plan = _fetch_user_plan(uid, tok)
                    _save_auth_session({
                        "access_token": tok,
                        "refresh_token": str(res.get("refresh_token") or ""),
                        "user_id": uid,
                        "email": str(user.get("email") or email),
                        "plan": plan,
                    })
                    st = _get_auth_status(refresh=False)
                    st["needs_email_confirm"] = False
                    self._send_json(st)
                    return
                self._send_json({
                    "needs_email_confirm": True,
                    "message": "Kayıt oluşturuldu! E-posta kutundaki doğrulama bağlantısına tıkladıktan sonra giriş yapabilirsin.",
                })
                return

            if path == "/api/auth/sync_session":
                payload = json.loads(self._read_body().decode("utf-8"))
                tok = str(payload.get("access_token") or "")
                rtok = str(payload.get("refresh_token") or "")
                user = payload.get("user") or {}
                uid = str(user.get("id") or "")
                email = str(user.get("email") or "")
                req_plan = str(payload.get("plan") or "free")
                if req_plan not in ("free", "pro_monthly", "pro_yearly"):
                    req_plan = "free"
                if not tok or not uid:
                    self._send_json({"detail": "Geçersiz oturum verisi."}, status=400)
                    return
                _save_auth_session({
                    "access_token": tok,
                    "refresh_token": rtok,
                    "user_id": uid,
                    "email": email,
                    "plan": req_plan,
                    "verified_at": int(time.time()),
                })
                # Arka planda sunucu dogrulamasi (Pydroid DNS yaniti bekletmeden)
                def _bg_verify():
                    try:
                        code_u, res_u = _supabase_request("GET", "/auth/v1/user", access_token=tok)
                        if code_u in (401, 403):
                            _clear_auth_session()
                            return
                        if code_u == 200 and isinstance(res_u, dict) and str(res_u.get("id") or "") == uid:
                            code_p, res_p = _supabase_request(
                                "GET",
                                f"/rest/v1/user_plans?user_id=eq.{urllib.parse.quote(uid)}&select=plan,expires_at",
                                access_token=tok,
                            )
                            if code_p == 200 and isinstance(res_p, list) and len(res_p) > 0:
                                real_plan = str(res_p[0].get("plan") or "free")
                                if real_plan not in ("free", "pro_monthly", "pro_yearly"):
                                    real_plan = "free"
                                _save_auth_session({
                                    "access_token": tok,
                                    "refresh_token": rtok,
                                    "user_id": uid,
                                    "email": email,
                                    "plan": real_plan,
                                    "verified_at": int(time.time()),
                                })
                    except Exception:
                        pass
                threading.Thread(target=_bg_verify, daemon=True).start()
                self._send_json(_get_auth_status(refresh=False))
                return

            if path == "/api/auth/logout":
                _clear_auth_session()
                self._send_json(_get_auth_status(refresh=False))
                return

            if path == "/api/check_updates":
                self._send_json(check_cloud_updates())
                return

            if path == "/api/install_update":
                url = str(UPDATE_STATE.get("installer_url") or "").strip()
                if not url:
                    self._send_json({"detail": "Kurulum adresi bulunamadi."}, status=400)
                    return
                dest_exe = os.path.join(tempfile.gettempdir(), "DistortedStudio_Setup.exe")
                req = urllib.request.Request(url, headers={"User-Agent": "DistortedStudio/1.0"})
                with urllib.request.urlopen(req, timeout=60.0) as resp, open(dest_exe, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                if os.name == "nt":
                    subprocess.Popen([dest_exe, "/SILENT"], close_fds=True)
                self._send_json({"status": "installing", "path": dest_exe})
                threading.Timer(0.6, lambda: os._exit(0)).start()
                return

            if path == "/api/daw/plugin_telemetry":
                payload = json.loads(self._read_body().decode("utf-8"))
                inst_id = str(payload.get("instance_id") or "").strip()
                if not inst_id:
                    self._send_json({"detail": "instance_id gerekli"}, status=400)
                    return
                payload["last_seen"] = time.time()
                DAW_LIVE_INSTANCES[inst_id] = payload
                cmd = DAW_REMOTE_COMMANDS.get(inst_id, {"gain_db": payload.get("gain_db", 0.0), "pan": payload.get("pan", 0.0), "width": payload.get("width", 1.0), "hpf_hz": 20.0})
                self._send_json({"status": "ok", "command": cmd})
                return

            if path == "/api/daw/plugin_command":
                payload = json.loads(self._read_body().decode("utf-8"))
                inst_id = str(payload.get("instance_id") or "").strip()
                if not inst_id:
                    self._send_json({"detail": "instance_id gerekli"}, status=400)
                    return
                DAW_REMOTE_COMMANDS[inst_id] = {
                    "gain_db": float(payload.get("gain_db", 0.0)),
                    "pan": float(payload.get("pan", 0.0)),
                    "width": float(payload.get("width", 1.0)),
                    "hpf_hz": float(payload.get("hpf_hz", 20.0)),
                }
                self._send_json({"status": "ok", "instance_id": inst_id, "command": DAW_REMOTE_COMMANDS[inst_id]})
                return

            if path == "/api/daw/plugin_ingest":
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                if not parsed["files"]:
                    self._send_json({"detail": "Ses dosyasi eksik."}, status=400)
                    return
                fitem = parsed["files"][0]
                ch_name = str(parsed["fields"].get("channel_name") or os.path.splitext(fitem["filename"] or "Beat_Bus")[0]).strip()
                p_mode = str(parsed["fields"].get("plugin_mode") or "bus_hub").strip()
                sig_mode = str(parsed["fields"].get("signal_mode") or "wet").strip().lower()
                safe_name = os.path.basename(fitem["filename"] or f"plugin_{uuid.uuid4().hex[:6]}.wav")
                dest = os.path.join(DAW_PLUGIN_DIR, f"{uuid.uuid4().hex[:6]}_{safe_name}")
                with open(dest, "wb") as out_f:
                    out_f.write(fitem["data"])
                DAW_PLUGIN_BUFFER.append({
                    "id": uuid.uuid4().hex[:8],
                    "channel_name": ch_name,
                    "plugin_mode": p_mode,
                    "signal_mode": sig_mode,
                    "path": dest,
                    "size_mb": round(len(fitem["data"]) / (1024 * 1024), 2),
                })
                self._send_json({"status": "ok", "buffered": len(DAW_PLUGIN_BUFFER), "channel_name": ch_name})
                return

            if path == "/api/daw/pull_plugin_streams":
                raw_b = self._read_body()
                payload = json.loads(raw_b.decode("utf-8")) if raw_b else {}
                session_id = str(payload.get("session_id") or "") or uuid.uuid4().hex[:12]
                channels_named = bool(payload.get("channels_named", True))
                signal_mode = str(payload.get("signal_mode") or "wet").lower()
                clear_after = bool(payload.get("clear_after", True))
                if not DAW_PLUGIN_BUFFER:
                    self._send_json({"detail": "VST3/AU eklentisinden henuz ses gelmedi. DAW icinde Distorted Bridge eklentisinden 'Studio\'ya Gonder' butonuna basin."}, status=400)
                    return
                sess = _get_session(session_id)
                upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
                os.makedirs(upload_dir, exist_ok=True)
                loaded_stems: List[AudioStem] = []
                is_single_bus = (len(DAW_PLUGIN_BUFFER) == 1 and DAW_PLUGIN_BUFFER[0].get("plugin_mode") == "bus_hub")
                for item in DAW_PLUGIN_BUFFER:
                    src_p = item["path"]
                    safe_name = os.path.basename(src_p)
                    dest = os.path.join(upload_dir, safe_name)
                    shutil.copy2(src_p, dest)
                    audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                    if is_single_bus:
                        split_dict, _ = separate_stereo_to_4stems(audio, sr, include_vocals=True)
                        role_map = {"drums": "drum_loop", "bass": "808", "vocals": "vocal_lead", "melody": "melody"}
                        name_map = {"drums": "Bus_Davul", "bass": "Bus_Bas_808", "vocals": "Bus_Vokal", "melody": "Bus_Melodi"}
                        for sk in ("drums", "bass", "vocals", "melody"):
                            arr = split_dict.get(sk)
                            if arr is None:
                                continue
                            fname_s = f"{name_map[sk]}.wav"
                            save_wav(os.path.join(upload_dir, fname_s), arr, sr)
                            sp = AudioStem(name=name_map[sk], filename=fname_s, audio=arr, sr=sr, role=role_map[sk])
                            sp.diagnostics.original_sr = orig_sr
                            sp.diagnostics.original_bit_depth = orig_bd
                            loaded_stems.append(sp)
                    else:
                        st = AudioStem(name=item["channel_name"], filename=safe_name, audio=audio, sr=sr)
                        st.diagnostics.original_sr = orig_sr
                        st.diagnostics.original_bit_depth = orig_bd
                        loaded_stems.append(st)

                prepared = prepare_stems(loaded_stems)
                stem_logs: Dict[str, str] = {}
                stem_conf: Dict[str, float] = {}
                if is_single_bus:
                    for st in prepared:
                        stem_logs[st.name] = f"Beat Bus VST3/AU akışından otomatik 4-stem ayrıştırıldı ('{st.role}')."
                        stem_conf[st.name] = 0.88
                elif not channels_named:
                    for st in prepared:
                        dsp_role, dsp_conf, dsp_reason = classify_stem_by_dsp(st.audio, st.sr)
                        st.role = dsp_role
                        stem_logs[st.name] = f"Eklenti kanalı DSP analizi: {dsp_reason}"
                        stem_conf[st.name] = dsp_conf
                else:
                    for st in prepared:
                        stem_logs[st.name] = f"VST3/AU kanal adına göre '{st.role}' sınıfına atandı."
                        stem_conf[st.name] = 0.94

                analysis = analyze_musical_features(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                sess["daw_signal_mode"] = signal_mode
                if clear_after:
                    DAW_PLUGIN_BUFFER.clear()
                self._send_json({
                    "session_id": session_id,
                    "daw_name": "VST3/AU Bridge",
                    "channels_named": channels_named,
                    "signal_mode": signal_mode,
                    "stem_count": len(prepared),
                    "stems": [
                        {
                            "name": s.name,
                            "role": s.role,
                            "confidence": stem_conf.get(s.name, 0.9),
                            "log": stem_logs.get(s.name, ""),
                            "daw_signal_mode": signal_mode,
                        }
                        for s in prepared
                    ],
                    "bpm": analysis.bpm,
                    "key": analysis.key,
                    "detected_genre": auto_detect_genre(prepared, analysis),
                    "vocal_info": vocal_info,
                    "sections": [
                        {"label": s.label, "start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2)}
                        for s in (getattr(analysis, "sections", None) or [])
                    ],
                })
                return

            if path == "/api/save_story_video":
                raw_vid = self._read_body()
                if not raw_vid:
                    self._send_json({"detail": "Video verisi bos."}, status=400)
                    return
                dl_dir = os.path.join(os.path.expanduser("~"), "Downloads")
                if not os.path.isdir(dl_dir):
                    dl_dir = os.path.join(APP_DATA_DIR, "exports")
                os.makedirs(dl_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                fname = f"distorted_studio_before_after_9x16_{ts}.webm"
                dest = os.path.join(dl_dir, fname)
                with open(dest, "wb") as vf:
                    vf.write(raw_vid)
                open_folder_in_os(dl_dir)
                self._send_json({"status": "ok", "saved_path": dest, "filename": fname})
                return

            if path == "/api/daw/open_bridge_folder":
                raw_b = self._read_body()
                payload = json.loads(raw_b.decode("utf-8")) if raw_b else {}
                target_dir = str(payload.get("folder_path") or "").strip() or get_default_bridge_dir(APP_DATA_DIR)
                os.makedirs(target_dir, exist_ok=True)
                opened = open_folder_in_os(target_dir)
                self._send_json({"status": "ok", "bridge_dir": target_dir, "opened": opened})
                return

            if path == "/api/daw/pull_channels":
                ct = self.headers.get("Content-Type", "")
                loaded_stems: List[AudioStem] = []
                channels_named = True
                signal_mode = "dry"
                daw_name = "DAW"
                session_id = ""
                if "multipart/form-data" in ct:
                    parsed = _parse_multipart(ct, self._read_body())
                    session_id = str(parsed["fields"].get("session_id") or "")
                    channels_named = str(parsed["fields"].get("channels_named", "1")).lower() in ("1", "true", "yes")
                    signal_mode = str(parsed["fields"].get("signal_mode", "dry")).lower()
                    daw_name = str(parsed["fields"].get("daw_name", "DAW"))
                    if not session_id:
                        session_id = uuid.uuid4().hex[:12]
                    sess = _get_session(session_id)
                    upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
                    os.makedirs(upload_dir, exist_ok=True)
                    for fitem in parsed["files"]:
                        safe_name = os.path.basename(fitem["filename"] or f"track_{uuid.uuid4().hex[:5]}.wav")
                        dest = os.path.join(upload_dir, safe_name)
                        with open(dest, "wb") as out_f:
                            out_f.write(fitem["data"])
                        audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                        st = AudioStem(name=os.path.splitext(safe_name)[0], filename=safe_name, audio=audio, sr=sr)
                        st.diagnostics.original_sr = orig_sr
                        st.diagnostics.original_bit_depth = orig_bd
                        loaded_stems.append(st)
                else:
                    raw_b = self._read_body()
                    payload = json.loads(raw_b.decode("utf-8")) if raw_b else {}
                    session_id = str(payload.get("session_id") or "") or uuid.uuid4().hex[:12]
                    channels_named = bool(payload.get("channels_named", True))
                    signal_mode = str(payload.get("signal_mode", "dry")).lower()
                    daw_name = str(payload.get("daw_name", "DAW"))
                    folder_path = str(payload.get("folder_path") or "").strip() or get_default_bridge_dir(APP_DATA_DIR)
                    rpp_path = str(payload.get("rpp_path") or "").strip()
                    sess = _get_session(session_id)
                    upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
                    os.makedirs(upload_dir, exist_ok=True)

                    source_items: List[Dict[str, Any]] = []
                    if rpp_path and os.path.isfile(rpp_path):
                        source_items = parse_reaper_rpp(rpp_path)
                    else:
                        for it in scan_bridge_folder(folder_path):
                            if it["ext"] == ".rpp":
                                source_items.extend(parse_reaper_rpp(it["path"]))
                            elif it["ext"] == ".als":
                                als_info = parse_ableton_als(it["path"])
                                source_items.extend(als_info.get("audio_files") or [])
                            elif it["ext"] == ".flp":
                                flp_info = parse_fl_studio_flp(it["path"])
                                # .flp stores channel/mixer metadata; audio stems in folder are matched below
                                continue
                            else:
                                source_items.append({"name": os.path.splitext(it["name"])[0], "path": it["path"]})

                    for it in source_items:
                        src_p = str(it["path"])
                        safe_name = os.path.basename(src_p)
                        dest = os.path.join(upload_dir, safe_name)
                        if os.path.abspath(src_p) != os.path.abspath(dest):
                            shutil.copy2(src_p, dest)
                        audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                        st = AudioStem(name=str(it.get("name") or os.path.splitext(safe_name)[0]), filename=safe_name, audio=audio, sr=sr)
                        st.diagnostics.original_sr = orig_sr
                        st.diagnostics.original_bit_depth = orig_bd
                        loaded_stems.append(st)

                if not loaded_stems:
                    self._send_json({"detail": "DAW Köprü klasöründe ses kanalı bulunamadı. DAW içinden stemleri Köprü Klasörüne dışa aktarın veya klasör seçin."}, status=400)
                    return

                prepared = prepare_stems(loaded_stems)
                stem_logs: Dict[str, str] = {}
                stem_conf: Dict[str, float] = {}
                if not channels_named:
                    for st in prepared:
                        dsp_role, dsp_conf, dsp_reason = classify_stem_by_dsp(st.audio, st.sr)
                        st.role = dsp_role
                        stem_logs[st.name] = f"İsimsiz kanal DSP analizi: {dsp_reason}"
                        stem_conf[st.name] = dsp_conf
                else:
                    for st in prepared:
                        stem_logs[st.name] = f"{daw_name} kanal adına göre '{st.role}' sınıfına atandı."
                        stem_conf[st.name] = 0.93

                analysis = analyze_musical_features(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                sess["daw_signal_mode"] = signal_mode
                self._send_json({
                    "session_id": session_id,
                    "daw_name": daw_name,
                    "channels_named": channels_named,
                    "signal_mode": signal_mode,
                    "stem_count": len(prepared),
                    "stems": [
                        {
                            "name": s.name,
                            "role": s.role,
                            "confidence": stem_conf.get(s.name, 0.9),
                            "log": stem_logs.get(s.name, ""),
                            "daw_signal_mode": signal_mode,
                        }
                        for s in prepared
                    ],
                    "bpm": analysis.bpm,
                    "key": analysis.key,
                    "detected_genre": auto_detect_genre(prepared, analysis),
                    "vocal_info": vocal_info,
                    "sections": [
                        {"label": s.label, "start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2)}
                        for s in (getattr(analysis, "sections", None) or [])
                    ],
                })
                return

            if path == "/api/session/new":
                sid = uuid.uuid4().hex[:12]
                _get_session(sid)
                self._send_json({"session_id": sid, "genres": GENRE_PROFILES, "producer_dna": DNA.profile})
                return

            if path in ("/api/upload_stems", "/api/append_stem", "/api/batch_master", "/api/upload_reference", "/api/split_stems", "/api/vocal/analyze_notes", "/api/vocal/analyze_arrangement", "/api/vocal/preview_chain", "/api/vocal/note_audio", "/api/vocal/analyze_repairs", "/api/vocal/generate_harmonies", "/api/vocal/comp_takes", "/api/atmos/binaural_preview", "/api/neural/upload_model", "/api/sequencer/render", "/api/sampler/upload_oneshot", "/api/pianoroll/render", "/api/sampler/slice_oneshot", "/api/project/preview_mix", "/api/project/stems_audio", "/api/playlist/render", "/api/playlist/stem_clip", "/api/audio/native_play", "/api/audio/native_stop", "/api/audio/native_mixer_update", "/api/audio/native_note", "/api/pianoroll/export_midi", "/api/project/export_split_mix", "/api/vocal/analyze_polyphonic", "/api/vocal/split_breath", "/api/vocal/align_lyrics", "/api/colab/take", "/api/audio/native_record", "/api/project/export_dsproj", "/api/project/import_dsproj", "/api/mix", "/api/override_analysis", "/api/ai_revise", "/api/dna/choose", "/api/dna/reject"):
                if not _get_auth_status(refresh=False).get("logged_in"):
                    self._send_json({"detail": "Yazılımı kullanmak için lütfen giriş yapın veya ücretsiz üye olun.", "auth_required": True}, status=401)
                    return

            if path == "/api/upload_stems":
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                session_id = parsed["fields"].get("session_id", "")
                if not session_id:
                    self._send_json({"detail": "session_id gerekli"}, status=400)
                    return
                auth_st = _get_auth_status(refresh=False)
                if auth_st.get("enforce_limits"):
                    max_stems = int((auth_st.get("free_limits") or {}).get("max_stems", 4))
                    if len(parsed["files"]) > max_stems:
                        self._send_json({"detail": f"Ücretsiz planda en fazla {max_stems} stem yüklenebilir. Pro plana geçerek sınırsız stem yükleyebilirsiniz.", "upgrade_required": True}, status=403)
                        return
                sess = _get_session(session_id)
                upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
                os.makedirs(upload_dir, exist_ok=True)
                loaded: List[AudioStem] = []
                for fitem in parsed["files"]:
                    safe_name = os.path.basename(fitem["filename"] or f"stem_{uuid.uuid4().hex[:6]}.wav")
                    dest = os.path.join(upload_dir, safe_name)
                    with open(dest, "wb") as out_f:
                        out_f.write(fitem["data"])
                    audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                    stem = AudioStem(name=os.path.splitext(safe_name)[0], filename=safe_name, audio=audio, sr=sr)
                    stem.diagnostics.original_sr = orig_sr
                    stem.diagnostics.original_bit_depth = orig_bd
                    loaded.append(stem)
                prepared = prepare_stems(loaded)
                analysis = analyze_musical_features(prepared)
                refine_vocal_subroles(prepared)
                promote_single_beat_stem(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                self._send_json({
                    "session_id": session_id,
                    "stem_count": len(prepared),
                    "stems": [{"name": s.name, "role": s.role} for s in prepared],
                    "bpm": analysis.bpm,
                    "key": analysis.key,
                    "detected_genre": auto_detect_genre(prepared, analysis),
                    "vocal_info": vocal_info,
                    "sections": [
                        {"label": s.label, "start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2)}
                        for s in (getattr(analysis, "sections", None) or [])
                    ],
                })
                return

            if path == "/api/upload_reference":
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                session_id = parsed["fields"].get("session_id", "")
                if not session_id or not parsed["files"]:
                    self._send_json({"detail": "session_id ve referans dosya gerekli."}, status=400)
                    return
                sess = _get_session(session_id)
                ref_dir = os.path.join(str(sess["dir"]), "reference")
                os.makedirs(ref_dir, exist_ok=True)
                fitem = parsed["files"][0]
                safe_name = os.path.basename(fitem["filename"] or f"ref_{uuid.uuid4().hex[:6]}.wav")
                dest = os.path.join(ref_dir, safe_name)
                with open(dest, "wb") as out_f:
                    out_f.write(fitem["data"])
                sess["reference_path"] = dest
                self._send_json({"status": "ok", "filename": safe_name})
                return

            if path == "/api/split_stems":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                include_vocals = bool(payload.get("include_vocals", True))
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                if not stems_list:
                    self._send_json({"detail": "Ayırmak için önce bir ses dosyası yükleyin."}, status=400)
                    return
                src = stems_list[0]
                split_dict, split_logs = separate_stereo_to_4stems(src.audio, src.sr, include_vocals=include_vocals)
                split_dir = os.path.join(str(sess["dir"]), "split_stems")
                os.makedirs(split_dir, exist_ok=True)
                new_stems: List[AudioStem] = []
                role_map = {"drums": "drums", "bass": "bass", "vocals": "vocal_lead", "melody": "melody"}
                name_map = {"drums": "Split_Davul.wav", "bass": "Split_Bas.wav", "vocals": "Split_Vokal.wav", "melody": "Split_Melodi.wav"}
                for key in ("drums", "bass", "vocals", "melody"):
                    arr = split_dict[key]
                    if float(np.max(np.abs(arr))) < 1e-6:
                        continue
                    fname = name_map[key]
                    fpath = os.path.join(split_dir, fname)
                    save_wav(fpath, arr, src.sr, bit_depth=24)
                    st = AudioStem(name=os.path.splitext(fname)[0], filename=fname, audio=arr, sr=src.sr)
                    st.role = role_map[key]
                    new_stems.append(st)
                prepared = prepare_stems(new_stems)
                analysis = analyze_musical_features(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                self._send_json({
                    "session_id": session_id,
                    "stem_count": len(prepared),
                    "stems": [{"name": s.name, "role": s.role} for s in prepared],
                    "bpm": analysis.bpm,
                    "key": analysis.key,
                    "detected_genre": auto_detect_genre(prepared, analysis),
                    "vocal_info": vocal_info,
                    "logs": split_logs,
                    "sections": [
                        {"label": s.label, "start_sec": round(float(s.start_sec), 2), "end_sec": round(float(s.end_sec), 2)}
                        for s in (getattr(analysis, "sections", None) or [])
                    ],
                })
                return

            if path == "/api/vocal/analyze_notes":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                analysis = sess.get("analysis")
                key_str = str(payload.get("key") or (getattr(analysis, "key", None) if analysis else None) or "C minor")
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Analiz edilecek gerçek vokal kaydı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                mel_data = analyze_vocal_melodyne_notes(target_stem.audio, target_stem.sr, key_str=key_str)
                mel_data["stem_name"] = target_stem.name
                self._send_json(mel_data)
                return

            if path == "/api/vocal/analyze_arrangement":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                analysis = sess.get("analysis")
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Analiz edilecek gerçek vokal kaydı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                arr_data = analyze_vocal_arrangement_suggestions(target_stem, analysis)
                self._send_json(arr_data)
                return

            if path == "/api/audio/native_record":
                import base64, io, wave, threading
                payload = json.loads(self._read_body().decode("utf-8"))
                action = str(payload.get("action") or "start")
                _sd = None
                try:
                    import sounddevice as _sd  # type: ignore
                except Exception:
                    _sd = None

                if action == "start":
                    if _NATIVE_REC_STATE["recording"]:
                        self._send_json({"status": "already_recording"})
                        return
                    dev_id = payload.get("device_id")
                    sr_n = int(payload.get("sr") or 48000)
                    _NATIVE_REC_STATE["frames"] = []
                    _NATIVE_REC_STATE["sr"] = sr_n
                    _NATIVE_REC_STATE["backend"] = None

                    if _sd is not None:
                        def _cb(indata, frames, time_info, status):
                            _NATIVE_REC_STATE["frames"].append(indata.copy())
                        st = _sd.InputStream(device=int(dev_id) if dev_id not in (None, "") else None, channels=1, samplerate=sr_n, callback=_cb)
                        st.start()
                        _NATIVE_REC_STATE["stream"] = st
                        _NATIVE_REC_STATE["backend"] = "sounddevice"
                        _NATIVE_REC_STATE["recording"] = True
                        self._send_json({"status": "recording", "sr": sr_n, "backend": "sounddevice"})
                        return

                    # Android Pydroid 3 fallback via pyjnius AudioRecord
                    try:
                        from jnius import autoclass  # type: ignore
                        AudioRecord = autoclass("android.media.AudioRecord")
                        AudioFormat = autoclass("android.media.AudioFormat")
                        MediaRecorderAudioSource = autoclass("android.media.MediaRecorder$AudioSource")
                        sr_n = int(payload.get("sr") or 44100)
                        _NATIVE_REC_STATE["sr"] = sr_n
                        min_buf = AudioRecord.getMinBufferSize(sr_n, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
                        buf_sz = max(4096, int(min_buf) * 2)
                        rec_obj = AudioRecord(MediaRecorderAudioSource.MIC, sr_n, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, buf_sz)
                        rec_obj.startRecording()
                        _NATIVE_REC_STATE["stream"] = rec_obj
                        _NATIVE_REC_STATE["backend"] = "android_audiorecord"
                        _NATIVE_REC_STATE["recording"] = True
                        def _android_loop():
                            chunk = bytearray(buf_sz)
                            while _NATIVE_REC_STATE.get("recording"):
                                n = rec_obj.read(chunk, 0, len(chunk))
                                if n > 0:
                                    pcm_arr = np.frombuffer(bytes(chunk[:n]), dtype=np.int16).astype(np.float32) / 32768.0
                                    _NATIVE_REC_STATE["frames"].append(pcm_arr)
                        threading.Thread(target=_android_loop, daemon=True).start()
                        self._send_json({"status": "recording", "sr": sr_n, "backend": "android_audiorecord"})
                        return
                    except Exception:
                        pass

                    self._send_json({"detail": "Mikrofon için Chrome tarayıcısında http://localhost:8000 adresini açın veya `sounddevice` kurun."}, status=400)
                    return
                else:
                    _NATIVE_REC_STATE["recording"] = False
                    st = _NATIVE_REC_STATE.get("stream")
                    if st is not None:
                        try:
                            st.stop()
                            if hasattr(st, "close"):
                                st.close()
                            elif hasattr(st, "release"):
                                st.release()
                        except Exception:
                            pass
                    _NATIVE_REC_STATE["stream"] = None
                    frames = _NATIVE_REC_STATE.get("frames") or []
                    if not frames:
                        self._send_json({"detail": "Kayıt verisi yakalanamadı."}, status=400)
                        return
                    rec = np.concatenate(frames, axis=0).reshape(-1)
                    sr_n = int(_NATIVE_REC_STATE.get("sr") or 48000)
                    pcm = (np.clip(rec, -1.0, 1.0) * 32767.0).astype(np.int16)
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr_n); wf.writeframes(pcm.tobytes())
                    self._send_json({
                        "status": "stopped",
                        "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                        "duration_sec": float(round(len(rec) / float(sr_n), 2)),
                    })
                    return

            if path == "/api/vst/scan":
                payload = json.loads(self._read_body().decode("utf-8"))
                custom_dir = str(payload.get("custom_dir") or "").strip()
                cat = scan_vst_directory(custom_dir if custom_dir else None)
                self._send_json({"count": cat.get("count", 0), "scanned_dirs": cat.get("scanned_dirs", []), "ok": True})
                return

            if path == "/api/sampler/upload_oneshot":
                import base64
                ct = self.headers.get("Content-Type", "")
                lane = "melody"
                session_id = ""
                safe_name = "oneshot.wav"
                raw_bytes = b""
                if "multipart/form-data" in ct:
                    parsed = _parse_multipart(ct, self._read_body())
                    session_id = str(parsed["fields"].get("session_id") or "")
                    lane = str(parsed["fields"].get("lane") or "melody").strip().lower()
                    if parsed["files"]:
                        fitem = parsed["files"][0]
                        safe_name = os.path.basename(fitem["filename"] or "oneshot.wav")
                        raw_bytes = fitem["data"]
                else:
                    payload = json.loads(self._read_body().decode("utf-8"))
                    session_id = str(payload.get("session_id") or "")
                    lane = str(payload.get("lane") or "melody").strip().lower()
                    safe_name = os.path.basename(str(payload.get("filename") or "oneshot.wav"))
                    b64 = str(payload.get("audio_b64") or "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64) if b64 else b""
                import re as _re_lane
                lane = _re_lane.sub(r"[^a-z0-9_]", "_", lane)[:24] or "melody"
                if not session_id:
                    session_id = uuid.uuid4().hex[:12]
                sess = _get_session(session_id)
                if not raw_bytes:
                    self._send_json({"detail": "Ses verisi boş."}, status=400)
                    return
                os_dir = os.path.join(str(sess["dir"]), "oneshots")
                os.makedirs(os_dir, exist_ok=True)
                dest = os.path.join(os_dir, f"{lane}_{safe_name}")
                with open(dest, "wb") as out_f:
                    out_f.write(raw_bytes)
                audio, sr_os, _, _ = load_audio_64bit(dest)
                default_m = 36.0 if lane == "bass808" else 60.0
                root_m = detect_oneshot_root_midi(audio, sr_os, default_midi=default_m)
                root_name = midi_to_note_name(root_m)
                sess.setdefault("oneshots", {})[lane] = {
                    "audio": audio, "sr": sr_os, "filename": safe_name,
                    "root_midi": root_m, "root_note": root_name,
                }
                mono_os = 0.5 * (audio[0] + audio[1]) if audio.ndim == 2 else audio
                bins = np.array_split(np.abs(mono_os), min(64, max(8, len(mono_os))))
                wf_peaks = [round(float(np.max(b)) if len(b) else 0.0, 3) for b in bins]
                mx_p = max(wf_peaks) if wf_peaks else 1.0
                if mx_p > 1e-6:
                    wf_peaks = [round(p / mx_p, 3) for p in wf_peaks]
                slices = detect_transient_slices(audio, sr_os, max_slices=16)
                self._send_json({
                    "ok": True,
                    "session_id": session_id,
                    "lane": lane,
                    "filename": safe_name,
                    "root_midi": root_m,
                    "root_note": root_name,
                    "duration_sec": round(float(audio.shape[1]) / float(sr_os), 3),
                    "waveform_peaks": wf_peaks,
                    "slices": slices,
                })
                return

            if path == "/api/project/stems_audio":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                out_stems = []
                for s in stems_list:
                    arr = s.audio
                    if arr is None or arr.shape[1] < 8:
                        continue
                    if arr.ndim == 1:
                        arr = np.vstack([arr, arr])
                    sr_q = int(getattr(s, "sr", 48000) or 48000)
                    pcm = (np.clip(arr.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setnchannels(2)
                        wf.setsampwidth(2)
                        wf.setframerate(sr_q)
                        wf.writeframes(pcm.tobytes())
                    out_stems.append({
                        "name": s.name,
                        "role": getattr(s, "role", "other"),
                        "offset_sec": float(getattr(s, "timeline_offset_sec", 0.0)),
                        "duration_sec": round(float(arr.shape[1]) / float(sr_q), 3),
                        "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    })
                self._send_json({"ok": True, "stems": out_stems})
                return

            if path == "/api/audio/native_stop":
                _stop_native_asio_stream()
                self._send_json({"ok": True, "playing": False})
                return

            if path == "/api/audio/native_mixer_update":
                payload = json.loads(self._read_body().decode("utf-8"))
                ui_states = {str(x.get("name")): x for x in (payload.get("stems_state") or []) if isinstance(x, dict)}
                with _NATIVE_PLAYER_LOCK:
                    for item in _NATIVE_PLAYER.get("stems", []):
                        st_ui = ui_states.get(item["name"])
                        if st_ui is not None:
                            item["mute"] = bool(st_ui.get("mute", item["mute"]))
                            item["solo"] = bool(st_ui.get("solo", item["solo"]))
                            item["gain"] = float(10.0 ** (np.clip(float(st_ui.get("gainDb", 0.0)), -36.0, 12.0) / 20.0))
                self._send_json({"ok": True})
                return

            if path == "/api/audio/native_play":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                if not stems_list:
                    self._send_json({"detail": "Projede henüz ses kanalı yok."}, status=400)
                    return
                try:
                    import sounddevice as _sd  # type: ignore
                except Exception:
                    self._send_json({"ok": False, "available": False, "fallback": "webaudio"})
                    return
                _stop_native_asio_stream()
                ui_states = {str(x.get("name")): x for x in (payload.get("stems_state") or []) if isinstance(x, dict)}
                sr_q = int(getattr(stems_list[0], "sr", 48000) or 48000)
                loop_flag = bool(payload.get("loop", True))
                out_dev = payload.get("device_index")
                prepared = []
                max_n = 0
                for s in stems_list:
                    arr = s.audio
                    if arr is None or arr.shape[1] < 8:
                        continue
                    if arr.ndim == 1:
                        arr = np.vstack([arr, arr])
                    st_ui = ui_states.get(s.name, {})
                    off_n = max(0, int(round(float(getattr(s, "timeline_offset_sec", 0.0)) * sr_q)))
                    max_n = max(max_n, off_n + arr.shape[1])
                    prepared.append({
                        "name": s.name,
                        "audio": arr.astype(np.float32, copy=False),
                        "offset_n": off_n,
                        "mute": bool(st_ui.get("mute", getattr(s, "mute", False))),
                        "solo": bool(st_ui.get("solo", getattr(s, "solo", False))),
                        "gain": float(10.0 ** (np.clip(float(st_ui.get("gainDb", getattr(s, "gain_db", 0.0))), -36.0, 12.0) / 20.0)),
                    })
                if not prepared or max_n < 16:
                    self._send_json({"detail": "Çalınacak ses kanalı bulunamadı."}, status=400)
                    return

                def _asio_cb(outdata, frames, time_info, status):
                    with _NATIVE_PLAYER_LOCK:
                        if not _NATIVE_PLAYER["playing"] or _NATIVE_PLAYER["max_n"] <= 0:
                            outdata.fill(0)
                            return
                        pos = _NATIVE_PLAYER["pos"]
                        mx = _NATIVE_PLAYER["max_n"]
                        items = _NATIVE_PLAYER["stems"]
                        any_solo = any(it["solo"] for it in items)
                        buf = np.zeros((frames, 2), dtype=np.float32)
                        rem = frames
                        write_off = 0
                        while rem > 0:
                            cur_end = min(mx, pos + rem)
                            chunk = cur_end - pos
                            if chunk > 0:
                                for it in items:
                                    if any_solo and not it["solo"]:
                                        continue
                                    if not any_solo and it["mute"]:
                                        continue
                                    a_s = pos - it["offset_n"]
                                    a_e = a_s + chunk
                                    a_len = it["audio"].shape[1]
                                    if a_e > 0 and a_s < a_len:
                                        s0 = max(0, a_s)
                                        s1 = min(a_len, a_e)
                                        d0 = write_off + (s0 - a_s)
                                        d1 = d0 + (s1 - s0)
                                        buf[d0:d1, 0] += it["audio"][0, s0:s1] * it["gain"]
                                        buf[d0:d1, 1] += it["audio"][1, s0:s1] * it["gain"]
                            pos += chunk
                            write_off += chunk
                            rem -= chunk
                            if pos >= mx:
                                if _NATIVE_PLAYER["loop"]:
                                    pos = 0
                                else:
                                    _NATIVE_PLAYER["playing"] = False
                                    break
                        _NATIVE_PLAYER["pos"] = pos
                        outdata[:] = np.tanh(buf * 0.92) / np.float32(np.tanh(0.92))

                try:
                    stream = _sd.OutputStream(
                        samplerate=sr_q, channels=2, dtype="float32",
                        device=int(out_dev) if out_dev is not None else None,
                        callback=_asio_cb, blocksize=512, latency="low",
                    )
                    with _NATIVE_PLAYER_LOCK:
                        _NATIVE_PLAYER["stems"] = prepared
                        _NATIVE_PLAYER["pos"] = 0
                        _NATIVE_PLAYER["max_n"] = max_n
                        _NATIVE_PLAYER["loop"] = loop_flag
                        _NATIVE_PLAYER["sr"] = sr_q
                        _NATIVE_PLAYER["playing"] = True
                        _NATIVE_PLAYER["stream"] = stream
                    stream.start()
                    dev_info = _sd.query_devices(stream.device)
                    self._send_json({
                        "ok": True, "available": True, "backend": "asio_native",
                        "device": dev_info.get("name", "ASIO/CoreAudio"),
                        "active_count": len(prepared),
                        "duration_sec": round(float(max_n) / float(sr_q), 2),
                    })
                except Exception as exc:
                    self._send_json({"ok": False, "available": False, "fallback": "webaudio", "detail": str(exc)})
                return

            if path == "/api/audio/native_note":
                payload = json.loads(self._read_body().decode("utf-8"))
                try:
                    import sounddevice as _sd  # type: ignore
                except Exception:
                    self._send_json({"ok": False, "available": False})
                    return
                session_id = str(payload.get("session_id") or "")
                midi = float(payload.get("midi") or 60.0)
                role = str(payload.get("role") or "melody")
                os_key = "bass808" if role == "808" else "melody"
                sess = _get_session(session_id) if session_id else {}
                os_entry = (sess.get("oneshots") or {}).get(os_key)
                sr_q = 48000
                if isinstance(os_entry, dict) and os_entry.get("audio") is not None:
                    shifted = _resample_oneshot(os_entry["audio"], midi - float(os_entry.get("root_midi", 60.0)))
                    sig = shifted[:, : min(shifted.shape[1], int(1.5 * sr_q))].T.astype(np.float32)
                    sr_q = int(os_entry.get("sr", 48000))
                else:
                    tt = np.arange(int(0.4 * sr_q), dtype=np.float64) / sr_q
                    f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
                    m = (0.5 * np.sin(2 * np.pi * f0 * tt) * np.exp(-tt * 6.0)).astype(np.float32)
                    sig = np.column_stack([m, m])
                _sd.play(sig, sr_q, blocking=False)
                self._send_json({"ok": True, "backend": "asio_native"})
                return

            if path == "/api/pianoroll/export_midi":
                import base64
                payload = json.loads(self._read_body().decode("utf-8"))
                notes = payload.get("notes") or []
                bpm = float(payload.get("bpm") or 130.0)
                mid_bytes = export_notes_to_midi_bytes(notes, bpm)
                self._send_json({
                    "ok": True,
                    "filename": f"DistortedStudio_PianoRoll_{int(bpm)}BPM.mid",
                    "midi_b64": base64.b64encode(mid_bytes).decode("ascii"),
                })
                return

            if path == "/api/playlist/stem_clip":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                stem_name = str(payload.get("stem_name") or "")
                action = str(payload.get("action") or "nudge")
                bpm = float(payload.get("bpm") or 130.0)
                bar_sec = 4.0 * 60.0 / max(55.0, bpm)
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                st = next((s for s in stems_list if s.name == stem_name), None)
                if st is None:
                    self._send_json({"detail": "Stem bulunamadı."}, status=404)
                    return
                sr_q = int(getattr(st, "sr", 48000) or 48000)
                if action == "nudge":
                    delta_bars = float(payload.get("delta_bars") or 0.0)
                    cur_off = float(getattr(st, "timeline_offset_sec", 0.0))
                    st.timeline_offset_sec = max(0.0, cur_off + delta_bars * bar_sec)
                    self._send_json({"ok": True, "action": "nudge", "offset_sec": round(st.timeline_offset_sec, 3)})
                    return
                if action == "split":
                    split_bar = float(payload.get("split_bar") or 2.0)
                    cur_off = float(getattr(st, "timeline_offset_sec", 0.0))
                    rel_sec = split_bar * bar_sec - cur_off
                    split_idx = int(round(rel_sec * sr_q))
                    arr = st.audio
                    if arr is None or split_idx <= 64 or split_idx >= arr.shape[1] - 64:
                        self._send_json({"detail": "Bu noktada ses klibi bölünemez."}, status=400)
                        return
                    left_arr = arr[:, :split_idx].copy()
                    right_arr = arr[:, split_idx:].copy()
                    st.audio = left_arr
                    part_name = f"{st.name}_B{int(split_bar)+1}"
                    idx_u = 2
                    while any(x.name == part_name for x in stems_list):
                        part_name = f"{st.name}_P{idx_u}"
                        idx_u += 1
                    new_st = AudioStem(name=part_name, filename=f"{part_name}.wav", sr=sr_q, audio=right_arr, role=getattr(st, "role", "other"))
                    new_st.timeline_offset_sec = split_bar * bar_sec
                    stems_list.append(new_st)
                    sess["stems"] = stems_list
                    self._send_json({
                        "ok": True, "action": "split",
                        "left_duration_sec": round(float(left_arr.shape[1]) / float(sr_q), 4),
                        "new_stem": {
                            "name": part_name, "role": new_st.role,
                            "offset_sec": round(new_st.timeline_offset_sec, 4),
                            "duration_sec": round(float(right_arr.shape[1]) / float(sr_q), 4),
                        },
                    })
                    return
                if action == "trim":
                    arr = st.audio
                    if arr is None or arr.shape[1] < 64:
                        self._send_json({"detail": "Kırpılacak ses verisi yok."}, status=400)
                        return
                    side = str(payload.get("side") or "right")
                    delta_sec = float(payload.get("delta_sec") or 0.0)
                    fade_n = min(96, int(0.002 * sr_q))
                    if side == "left":
                        cut_n = int(round(delta_sec * sr_q))
                        if cut_n <= 0 or cut_n >= arr.shape[1] - 64:
                            self._send_json({"detail": "Geçersiz sol kırpma noktası."}, status=400)
                            return
                        new_arr = arr[:, cut_n:].copy()
                        if fade_n > 2 and new_arr.shape[1] > fade_n:
                            new_arr[:, :fade_n] *= np.linspace(0.0, 1.0, fade_n)[None, :]
                        st.audio = new_arr
                        st.timeline_offset_sec = max(0.0, float(getattr(st, "timeline_offset_sec", 0.0)) + float(cut_n) / float(sr_q))
                    else:
                        keep_sec = float(payload.get("keep_sec") or (float(arr.shape[1]) / float(sr_q) + delta_sec))
                        keep_n = max(64, min(arr.shape[1], int(round(keep_sec * sr_q))))
                        new_arr = arr[:, :keep_n].copy()
                        if fade_n > 2 and new_arr.shape[1] > fade_n:
                            new_arr[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n)[None, :]
                        st.audio = new_arr
                    self._send_json({
                        "ok": True, "action": "trim",
                        "offset_sec": round(float(getattr(st, "timeline_offset_sec", 0.0)), 4),
                        "duration_sec": round(float(st.audio.shape[1]) / float(sr_q), 4),
                    })
                    return
                if action == "move":
                    new_off_sec = max(0.0, float(payload.get("offset_sec") or 0.0))
                    st.timeline_offset_sec = new_off_sec
                    self._send_json({"ok": True, "action": "move", "offset_sec": round(new_off_sec, 4)})
                    return
                if action == "fade":
                    arr = st.audio
                    if arr is None or arr.shape[1] < 32:
                        self._send_json({"detail": "Fade uygulanacak ses verisi yok."}, status=400)
                        return
                    fi_sec = max(0.0, float(payload.get("fade_in_sec") or 0.0))
                    fo_sec = max(0.0, float(payload.get("fade_out_sec") or 0.0))
                    out = arr.astype(np.float64, copy=True)
                    fi_n = min(out.shape[1] // 2, int(round(fi_sec * sr_q)))
                    fo_n = min(out.shape[1] // 2, int(round(fo_sec * sr_q)))
                    if fi_n > 4:
                        curve_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi_n)))
                        out[:, :fi_n] *= curve_in[None, :]
                    if fo_n > 4:
                        curve_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo_n)))
                        out[:, -fo_n:] *= curve_out[None, :]
                    st.audio = out
                    self._send_json({"ok": True, "action": "fade", "fade_in_sec": fi_sec, "fade_out_sec": fo_sec})
                    return
                if action == "pitch_warp":
                    arr = st.audio
                    if arr is None or arr.shape[1] < 64:
                        self._send_json({"detail": "Ses verisi yok."}, status=400)
                        return
                    pitch_st = float(np.clip(payload.get("pitch_st") or 0.0, -12.0, 12.0))
                    stretch = float(np.clip(payload.get("stretch_ratio") or 1.0, 0.5, 2.0))
                    out = arr.astype(np.float64, copy=True)
                    if abs(stretch - 1.0) > 0.015:
                        out = _time_stretch_keep_pitch(out, stretch, sr_q)
                    if abs(pitch_st) > 0.05:
                        # Pitch shift while keeping duration via stretch compensation
                        r_p = 2.0 ** (pitch_st / 12.0)
                        out = _resample_oneshot(out, pitch_st)
                        out = _time_stretch_keep_pitch(out, r_p, sr_q)
                    st.audio = out
                    self._send_json({
                        "ok": True, "action": "pitch_warp",
                        "duration_sec": round(float(out.shape[1]) / float(sr_q), 4),
                    })
                    return
                if action == "duplicate":
                    target_bar = max(0.0, float(payload.get("target_bar") or 0.0))
                    copy_name = f"{st.name}_Copy"
                    idx_c = 2
                    while any(x.name == copy_name for x in stems_list):
                        copy_name = f"{st.name}_C{idx_c}"
                        idx_c += 1
                    new_st = AudioStem(name=copy_name, filename=f"{copy_name}.wav", sr=sr_q, audio=st.audio.copy(), role=getattr(st, "role", "other"))
                    new_st.timeline_offset_sec = target_bar * bar_sec
                    stems_list.append(new_st)
                    sess["stems"] = stems_list
                    self._send_json({
                        "ok": True, "action": "duplicate",
                        "new_stem": {
                            "name": copy_name, "role": new_st.role,
                            "offset_sec": round(new_st.timeline_offset_sec, 4),
                            "duration_sec": round(float(new_st.audio.shape[1]) / float(sr_q), 4),
                        },
                    })
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/playlist/render":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                bpm = float(payload.get("bpm") or 130.0)
                total_bars = int(max(2, min(256, int(payload.get("total_bars") or 16))))
                clips = payload.get("clips") or []
                seq_patterns = payload.get("seq_patterns") or {}
                pr_patterns = payload.get("pr_patterns") or {}
                sampler_params = payload.get("sampler_params") or {}
                key_str = str(payload.get("key") or "C minor")
                swing = float(payload.get("swing") or 0.0)
                humanize = float(payload.get("humanize") or 0.0)
                strum_ms = float(payload.get("strum_ms") or 0.0)
                chorus_mix = float(payload.get("chorus_mix") or 0.0)
                reverb_mix = float(payload.get("reverb_mix") or 0.0)
                sr_q = 48000
                oneshots_map = {
                    k: (v["audio"], v["sr"])
                    for k, v in (sess.get("oneshots") or {}).items()
                    if isinstance(v, dict) and v.get("audio") is not None
                }
                rendered = render_playlist_arrangement(
                    sr=sr_q, bpm=bpm, total_bars=total_bars,
                    playlist_clips=clips, seq_patterns=seq_patterns, pr_patterns=pr_patterns,
                    oneshots=oneshots_map, sampler_params=sampler_params,
                    key_str=key_str, swing=swing, humanize=humanize,
                    strum_ms=strum_ms, chorus_mix=chorus_mix, reverb_mix=reverb_mix,
                )
                if not rendered:
                    self._send_json({"detail": "Playlist üzerinde aktif bir pattern bloğu yok."}, status=400)
                    return
                role_map = {"Playlist_Beat": "drum_loop", "Playlist_Melodi": "melody", "Playlist_808": "808"}
                added = []
                max_n = max(arr.shape[1] for arr in rendered.values())
                mix_buf = np.zeros((2, max_n), dtype=np.float64)
                for s_name, arr in rendered.items():
                    rl = role_map.get(s_name, "other")
                    ex = next((s for s in stems_list if s.name == s_name), None)
                    if ex is not None:
                        ex.audio = arr.copy()
                    else:
                        stems_list.append(AudioStem(name=s_name, filename=f"{s_name}.wav", sr=sr_q, audio=arr.copy(), role=rl))
                    added.append({"name": s_name, "role": rl})
                    mix_buf[:, : arr.shape[1]] += arr
                sess["stems"] = stems_list
                auto_lanes = payload.get("auto_lanes") or {}
                if auto_lanes:
                    sess["auto_lanes"] = auto_lanes
                    mix_buf = apply_playlist_automation(mix_buf, sr_q, bpm, auto_lanes)
                mix_buf = np.tanh(mix_buf * 0.92) / np.tanh(0.92)
                pcm = (np.clip(mix_buf.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_q)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "ok": True,
                    "added_stems": added,
                    "duration_sec": round(float(max_n) / float(sr_q), 2),
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/project/export_split_mix":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                mode = str(payload.get("mode") or "instrumental").lower()
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                vocal_roles = {"vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib", "vocals"}
                picked = [
                    s for s in stems_list
                    if (getattr(s, "role", "") in vocal_roles) == (mode == "acapella")
                    and s.audio is not None and s.audio.shape[1] >= 16
                ]
                if not picked:
                    lbl_m = "vokal (Acapella)" if mode == "acapella" else "enstrümantal"
                    self._send_json({"detail": f"Projede {lbl_m} kanalı bulunamadı."}, status=400)
                    return
                sr_q = int(getattr(picked[0], "sr", 48000) or 48000)
                max_n = max(int(round(float(getattr(s, "timeline_offset_sec", 0.0)) * sr_q)) + s.audio.shape[1] for s in picked)
                mix_buf = np.zeros((2, max_n), dtype=np.float64)
                for s in picked:
                    arr = s.audio if s.audio.ndim == 2 else np.vstack([s.audio, s.audio])
                    off_n = max(0, int(round(float(getattr(s, "timeline_offset_sec", 0.0)) * sr_q)))
                    mix_buf[:, off_n : off_n + arr.shape[1]] += arr
                pk = float(np.max(np.abs(mix_buf)))
                if pk > 0.94:
                    mix_buf = mix_buf / pk * 0.94
                pcm = (np.clip(mix_buf.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr_q); wf.writeframes(pcm.tobytes())
                self._send_json({
                    "ok": True,
                    "filename": f"DistortedStudio_{mode}.wav",
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/project/preview_mix":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                if not stems_list:
                    self._send_json({"detail": "Projede henüz ses kanalı yok. Beat Sequencer veya Piano Roll ile kanal ekleyin."}, status=400)
                    return
                ui_states = {str(x.get("name")): x for x in (payload.get("stems_state") or []) if isinstance(x, dict)}
                any_solo = any(bool(ui_states.get(s.name, {}).get("solo", getattr(s, "solo", False))) for s in stems_list)
                sr_q = int(getattr(stems_list[0], "sr", 48000) or 48000)
                max_n = 0
                active_items = []
                for s in stems_list:
                    st_ui = ui_states.get(s.name, {})
                    is_solo = bool(st_ui.get("solo", getattr(s, "solo", False)))
                    is_mute = bool(st_ui.get("mute", getattr(s, "mute", False)))
                    if any_solo and not is_solo:
                        continue
                    if not any_solo and is_mute:
                        continue
                    arr = s.audio
                    if arr is None or arr.shape[1] < 8:
                        continue
                    if arr.ndim == 1:
                        arr = np.vstack([arr, arr])
                    gain_db = float(st_ui.get("gainDb", getattr(s, "gain_db", 0.0)))
                    off_n = max(0, int(round(float(getattr(s, "timeline_offset_sec", 0.0)) * sr_q)))
                    max_n = max(max_n, off_n + arr.shape[1])
                    active_items.append((arr, 10.0 ** (np.clip(gain_db, -36.0, 12.0) / 20.0), off_n))
                if not active_items or max_n < 16:
                    self._send_json({"detail": "Dinlenecek aktif (susturulmamış) kanal bulunamadı."}, status=400)
                    return
                mix_buf = np.zeros((2, max_n), dtype=np.float64)
                for arr, g_lin, off_n in active_items:
                    end_n = off_n + arr.shape[1]
                    mix_buf[:, off_n:end_n] += arr * g_lin
                pk = float(np.max(np.abs(mix_buf)))
                if pk > 0.94:
                    mix_buf = np.tanh(mix_buf / max(1.0, pk) * 0.95) / np.tanh(0.95) * 0.94
                pcm = (np.clip(mix_buf.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_q)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "ok": True,
                    "active_count": len(active_items),
                    "duration_sec": round(float(max_n) / float(sr_q), 2),
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/sampler/slice_oneshot":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                lane = str(payload.get("lane") or "melody").strip().lower()
                sess = _get_session(session_id)
                os_entry = (sess.get("oneshots") or {}).get(lane)
                if not isinstance(os_entry, dict):
                    self._send_json({"detail": "Bu kanalda yüklü One-Shot bulunamadı."}, status=404)
                    return
                slices = detect_transient_slices(os_entry["audio"], os_entry["sr"], max_slices=16)
                self._send_json({"ok": True, "lane": lane, "slices": slices})
                return

            if path == "/api/sequencer/render":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                bpm = float(payload.get("bpm") or 130.0)
                bars = int(max(1, min(16, int(payload.get("bars") or 2))))
                lanes_in = payload.get("lanes") or payload.get("pattern") or {}
                swing = float(payload.get("swing") or 0.0)
                humanize = float(payload.get("humanize") or 0.0)
                key_str = str(payload.get("key") or "C minor")
                split_stems = bool(payload.get("split_stems", False))
                preview_only = bool(payload.get("preview_only", False))
                sr_q = 48000
                oneshots_map = {
                    k: (v["audio"], v["sr"])
                    for k, v in (sess.get("oneshots") or {}).items()
                    if isinstance(v, dict) and v.get("audio") is not None
                }
                sampler_params = payload.get("sampler_params") or {}
                bus_glue = bool(payload.get("bus_glue", True))
                sidechain_808 = float(payload.get("sidechain_808") or 0.0)
                mix_buf, per_lane = render_advanced_step_sequencer(
                    sr=sr_q, bpm=bpm, bars=bars, lanes=lanes_in,
                    oneshots=oneshots_map, swing=swing, humanize=humanize, key_str=key_str,
                    sampler_params=sampler_params, bus_glue=bus_glue, sidechain_808=sidechain_808,
                )
                added_stems = []
                stem_name = str(payload.get("name") or f"StepSeq_{int(bpm)}BPM")
                if not preview_only:
                    if split_stems:
                        lane_role_map = {
                            "kick": ("Seq_Kick", "kick"),
                            "snare": ("Seq_Snare", "snare"),
                            "clap": ("Seq_Clap", "clap"),
                            "hat": ("Seq_Hat", "hihat"),
                            "bass808": ("Seq_808", "808"),
                        }
                        for ln, arr in per_lane.items():
                            if float(np.max(np.abs(arr))) < 1e-4:
                                continue
                            s_nm, s_rl = lane_role_map.get(ln, (f"Seq_{ln}", "drum_loop"))
                            ex = next((s for s in stems_list if s.name == s_nm), None)
                            if ex is not None:
                                ex.audio = arr.copy()
                            else:
                                stems_list.append(AudioStem(name=s_nm, filename=f"{s_nm}.wav", sr=sr_q, audio=arr.copy(), role=s_rl))
                            added_stems.append({"name": s_nm, "role": s_rl})
                    else:
                        ex = next((s for s in stems_list if s.name == stem_name), None)
                        if ex is not None:
                            ex.audio = mix_buf.copy()
                        else:
                            stems_list.append(AudioStem(name=stem_name, filename=f"{stem_name}.wav", sr=sr_q, audio=mix_buf.copy(), role="drum_loop"))
                        added_stems.append({"name": stem_name, "role": "drum_loop"})
                    sess["stems"] = stems_list
                pcm = (np.clip(mix_buf.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_q)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "stem_name": stem_name,
                    "added_stems": added_stems,
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/pianoroll/render":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                bpm = float(payload.get("bpm") or 130.0)
                bars = int(max(1, min(16, int(payload.get("bars") or 2))))
                notes = payload.get("notes") or []
                target_role = str(payload.get("target_role") or "melody").strip().lower()
                attack_ms = float(payload.get("attack_ms") if payload.get("attack_ms") is not None else 4.0)
                release_ms = float(payload.get("release_ms") if payload.get("release_ms") is not None else 95.0)
                preview_only = bool(payload.get("preview_only", False))
                os_key = "bass808" if target_role == "808" else "melody"
                os_entry = (sess.get("oneshots") or {}).get(os_key)
                os_audio = os_entry["audio"] if isinstance(os_entry, dict) else None
                os_sr = os_entry["sr"] if isinstance(os_entry, dict) else None
                root_override = payload.get("root_midi")
                root_m = float(root_override) if root_override is not None else (os_entry.get("root_midi") if isinstance(os_entry, dict) else None)
                sr_q = 48000
                sampler_params = payload.get("sampler_params") or {}
                strum_ms = float(payload.get("strum_ms") or 0.0)
                chorus_mix = float(payload.get("chorus_mix") or 0.0)
                reverb_mix = float(payload.get("reverb_mix") or 0.0)
                mel_buf = render_piano_roll_melody(
                    sr=sr_q, bpm=bpm, bars=bars, notes=notes,
                    oneshot_audio=os_audio, oneshot_sr=os_sr,
                    root_midi=root_m, attack_ms=attack_ms, release_ms=release_ms,
                    sampler_params=sampler_params, strum_ms=strum_ms,
                    chorus_mix=chorus_mix, reverb_mix=reverb_mix,
                )
                role_val = "808" if target_role == "808" else "melody"
                stem_name = str(payload.get("name") or (f"PianoRoll_808_{int(bpm)}BPM" if target_role == "808" else f"PianoRoll_Melody_{int(bpm)}BPM"))
                if not preview_only:
                    ex = next((s for s in stems_list if s.name == stem_name), None)
                    if ex is not None:
                        ex.audio = mel_buf.copy()
                    else:
                        stems_list.append(AudioStem(name=stem_name, filename=f"{stem_name}.wav", sr=sr_q, audio=mel_buf.copy(), role=role_val))
                    sess["stems"] = stems_list
                pcm = (np.clip(mel_buf.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_q)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "stem_name": stem_name,
                    "role": role_val,
                    "used_oneshot": os_entry["filename"] if isinstance(os_entry, dict) else "Dahili 64-bit Harmonic Synth",
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/samples/load_to_session":
                import re as _re_s
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                cat = str(payload.get("category") or "drum").strip().lower()
                rel = str(payload.get("relpath") or "")
                lane = _re_s.sub(r"[^a-z0-9_]", "_", str(payload.get("lane") or "melody").strip().lower())[:24] or "melody"
                cat_map = {"drum": "drum", "drums": "drum", "instrument": "instrument", "instruments": "instrument", "bass808": "bass_808", "bass_808": "bass_808", "loops_fx": "loops_fx"}
                sub = cat_map.get(cat, "drum")
                base_d = os.path.realpath(os.path.join(BASE_DIR, "samples", sub))
                target = os.path.realpath(os.path.join(base_d, rel))
                if not rel or not target.startswith(base_d + os.sep) or not os.path.isfile(target):
                    self._send_json({"detail": "Sample dosyası bulunamadı."}, status=404)
                    return
                if not session_id:
                    session_id = uuid.uuid4().hex[:12]
                sess = _get_session(session_id)
                audio, sr_os, _, _ = load_audio_64bit(target)
                safe_name = os.path.basename(target)
                if sub == "loops_fx":
                    role_guess = "fx" if any(k in safe_name.lower() for k in ("fx", "riser", "impact", "sweep", "down")) else "melody"
                    st_track = StemTrack(name=os.path.splitext(safe_name)[0], audio=audio, sr=sr_os, role=role_guess)
                    sess.setdefault("stems", []).append(st_track)
                    sess["sr"] = sr_os
                    prepared = sess["stems"]
                    analysis = analyze_musical_features(prepared)
                    sess["analysis"] = analysis
                    det_genre = auto_detect_genre(prepared, analysis)
                    self._send_json({
                        "ok": True,
                        "session_id": session_id,
                        "kind": "stem",
                        "name": st_track.name,
                        "role": role_guess,
                        "bpm": analysis.bpm,
                        "key": analysis.key,
                        "detected_genre": det_genre,
                    })
                    return
                default_m = 36.0 if sub == "bass_808" or lane == "bass808" else 60.0
                root_m = detect_oneshot_root_midi(audio, sr_os, default_midi=default_m)
                root_name = midi_to_note_name(root_m)
                sess.setdefault("oneshots", {})[lane] = {
                    "audio": audio, "sr": sr_os, "filename": safe_name,
                    "root_midi": root_m, "root_note": root_name,
                }
                self._send_json({
                    "ok": True,
                    "session_id": session_id,
                    "kind": "oneshot",
                    "lane": lane,
                    "filename": safe_name,
                    "root_midi": root_m,
                    "root_note": root_name,
                })
                return

            if path == "/api/analyze_genre":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id) if session_id else {}
                stems_list = sess.get("stems") or []
                channels = payload.get("channels") or []
                bpm_in = float(payload.get("bpm") or 140.0)
                if stems_list:
                    analysis = analyze_musical_features(stems_list)
                    sess["analysis"] = analysis
                    det = auto_detect_genre(stems_list, analysis)
                    self._send_json({
                        "ok": True,
                        "detected_genre": det,
                        "bpm": analysis.bpm,
                        "key": analysis.key,
                        "source": "audio_dsp",
                    })
                    return
                # Fallback when user has unrendered Channel Rack tracks
                roles = " ".join(str(c.get("type", "") + " " + c.get("name", "")) for c in channels).lower()
                if bpm_in >= 136 and ("808" in roles or "drill" in roles):
                    det = "drill" if "drill" in roles or bpm_in >= 142 else "trap"
                elif bpm_in <= 98 and ("boom" in roles or "drum" in roles):
                    det = "boombap"
                elif "afro" in roles or (100 <= bpm_in <= 118):
                    det = "afro"
                elif "rnb" in roles or "vokal" in roles:
                    det = "rnb"
                else:
                    det = "trap"
                self._send_json({"ok": True, "detected_genre": det, "bpm": bpm_in, "key": str(payload.get("key") or "C minor"), "source": "channel_rack"})
                return

            if path == "/api/projects/save":
                import re as _re_p
                payload = json.loads(self._read_body().decode("utf-8"))
                proj_name = str(payload.get("name") or "Yeni Produksiyon").strip() or "Yeni Produksiyon"
                safe_base = _re_p.sub(r"[^a-zA-Z0-9_\- ]", "_", proj_name).strip().replace(" ", "_")[:60] or "Proje"
                pdir = os.path.join(BASE_DIR, "projects")
                os.makedirs(pdir, exist_ok=True)
                fpath = os.path.join(pdir, f"{safe_base}.dsproj")
                with open(fpath, "w", encoding="utf-8") as pf:
                    json.dump(payload, pf, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, "filename": f"{safe_base}.dsproj", "name": proj_name, "path": f"projects/{safe_base}.dsproj"})
                return

            if path == "/api/projects/load":
                payload = json.loads(self._read_body().decode("utf-8"))
                fn = os.path.basename(str(payload.get("filename") or ""))
                pdir = os.path.realpath(os.path.join(BASE_DIR, "projects"))
                fpath = os.path.realpath(os.path.join(pdir, fn))
                if not fn.endswith(".dsproj") or not fpath.startswith(pdir + os.sep) or not os.path.isfile(fpath):
                    self._send_json({"detail": "Proje dosyası bulunamadı."}, status=404)
                    return
                with open(fpath, "r", encoding="utf-8") as pf:
                    data = json.load(pf)
                self._send_json({"ok": True, "project": data, "filename": fn})
                return


            if path == "/api/stems/time_stretch":
                payload = json.loads(self._read_body().decode("utf-8"))
                sid = str(payload.get("session_id") or "")
                source_bpm = float(payload.get("source_bpm") or 140.0)
                target_bpm = float(payload.get("target_bpm") or 140.0)
                rate = max(0.5, min(2.0, target_bpm / max(30.0, source_bpm)))
                stretched_names = []
                if sid:
                    sess = _get_session(sid)
                    for st in (sess.get("stems") or []):
                        if getattr(st, "audio", None) is not None and len(st.audio) > 2048:
                            st.audio = _phase_vocoder_stretch(st.audio, rate=rate)
                            stretched_names.append(st.name)
                    if isinstance(sess.get("analysis"), dict):
                        sess["analysis"]["bpm"] = target_bpm
                self._send_json({"ok": True, "rate": round(rate, 4), "target_bpm": target_bpm, "stretched": stretched_names})
                return

            if path == "/api/stems/remove":
                payload = json.loads(self._read_body().decode("utf-8"))
                sid = str(payload.get("session_id") or "")
                sname = str(payload.get("stem_name") or "").strip()
                clear_all = bool(payload.get("clear_all"))
                if sid:
                    sess = _get_session(sid)
                    if clear_all:
                        sess["stems"] = []
                    elif sname:
                        sess["stems"] = [s for s in (sess.get("stems") or []) if s.name != sname]
                self._send_json({"ok": True})
                return

            if path == "/api/neural/download_model":
                payload = json.loads(self._read_body().decode("utf-8"))
                model_id = str(payload.get("model_id") or "dtln_vocal_clean")
                st_dl = start_curated_onnx_download(model_id)
                self._send_json(st_dl)
                return

            if path == "/api/neural/delete_model":
                payload = json.loads(self._read_body().decode("utf-8"))
                model_id = str(payload.get("model_id") or "")
                res_del = delete_curated_onnx_model(model_id)
                self._send_json(res_del, status=200 if res_del.get("ok") else 400)
                return

            if path == "/api/vocal/analyze_polyphonic":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Polifonik analiz için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                analysis = sess.get("analysis")
                key_str = str(payload.get("key") or (getattr(analysis, "key", None) if analysis else None) or "C minor")
                res_poly = analyze_polyphonic_vocal_notes(target_stem.audio, int(target_stem.sr), key_str=key_str)
                self._send_json(res_poly)
                return

            if path == "/api/vocal/split_breath":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Nefes ayırma için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                sr_b = int(target_stem.sr)
                b_thresh = float(payload.get("breath_thresh", 0.38))
                clean_v, breath_only, b_cnt = split_vocal_breath_channel(target_stem.audio, sr_b, breath_thresh=b_thresh)
                target_stem.audio = clean_v.copy()
                b_name = f"{target_stem.name}_Breath"
                ex = next((s for s in stems_list if s.name == b_name), None)
                if ex is not None:
                    ex.audio = breath_only.copy()
                    ex.role = "vocal_adlib"
                else:
                    stems_list.append(AudioStem(name=b_name, filename=f"{b_name}.wav", sr=sr_b, audio=breath_only.copy(), role="vocal_adlib"))
                peak = float(np.max(np.abs(breath_only))) + 1e-12
                norm = breath_only * (0.85 / peak) if peak > 0.85 else breath_only
                pcm = (np.clip(norm.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_b)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "breath_stem_name": b_name,
                    "breath_count": int(b_cnt),
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/vocal/align_lyrics":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Söz hizalama için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                lyrics = str(payload.get("lyrics") or "")
                aligned = align_lyrics_to_vocal_syllables(target_stem.audio, int(target_stem.sr), lyrics)
                self._send_json({"words": aligned, "count": len(aligned)})
                return

            if path == "/api/neural/upload_model":
                import base64
                payload = json.loads(self._read_body().decode("utf-8"))
                fname = os.path.basename(str(payload.get("filename") or "custom_model.onnx"))
                if not fname.lower().endswith(".onnx"):
                    self._send_json({"detail": "Yalnızca .onnx uzantılı nöral modeller yüklenebilir."}, status=400)
                    return
                raw_b64 = str(payload.get("data_b64") or "")
                raw_bytes = base64.b64decode(raw_b64)
                os.makedirs(MODELS_DIR, exist_ok=True)
                with open(os.path.join(MODELS_DIR, fname), "wb") as mf:
                    mf.write(raw_bytes)
                self._send_json(get_neural_status())
                return

            if path == "/api/atmos/binaural_preview":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                if not stems_list:
                    self._send_json({"detail": "Binaural ön-dinleme için önce kanalları yükleyin."}, status=400)
                    return
                sr_b = int(stems_list[0].sr)
                bin_audio, bin_log = render_atmos_binaural_preview(stems_list, sr=sr_b, max_sec=12.0)
                pcm = (np.clip(bin_audio.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_b)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "log": bin_log,
                    "duration_sec": float(round(bin_audio.shape[1] / float(sr_b), 2)),
                })
                return

            if path == "/api/vocal/generate_harmonies":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Armoni üretmek için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                analysis = sess.get("analysis")
                key_str = str(payload.get("key") or (getattr(analysis, "key", None) if analysis else None) or "C minor")
                intervals = payload.get("intervals") or ["third_up", "fifth_up", "octave_down"]
                add_to_session = bool(payload.get("add_to_session", False))
                sr_h = int(target_stem.sr)
                harm_list = generate_vocal_harmony_tracks(target_stem.audio, sr_h, key_str=key_str, intervals=intervals)
                out_tracks = []
                for h_item in harm_list:
                    arr2 = h_item["audio"]
                    peak = float(np.max(np.abs(arr2))) + 1e-12
                    norm = arr2 * (0.85 / peak) if peak > 0.85 else arr2
                    pcm = (np.clip(norm.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setnchannels(2)
                        wf.setsampwidth(2)
                        wf.setframerate(sr_h)
                        wf.writeframes(pcm.tobytes())
                    h_name = f"{target_stem.name}_{h_item['id']}"
                    if add_to_session:
                        existing = next((s for s in stems_list if s.name == h_name), None)
                        if existing is not None:
                            existing.audio = arr2.copy()
                            existing.role = "vocal_harmony"
                        else:
                            stems_list.append(AudioStem(name=h_name, filename=f"{h_name}.wav", sr=sr_h, audio=arr2.copy(), role="vocal_harmony"))
                    out_tracks.append({
                        "id": h_item["id"],
                        "name": h_name,
                        "label": h_item["label"],
                        "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    })
                self._send_json({"key": key_str, "tracks": out_tracks, "added_to_session": add_to_session})
                return

            if path == "/api/vocal/comp_takes":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                take_names = payload.get("take_names") or []
                regions = payload.get("regions") or []
                takes_objs = [s for n in take_names for s in stems_list if s.name == n]
                if not takes_objs:
                    self._send_json({"detail": "Birleştirilecek vokal take kanalları bulunamadı."}, status=400)
                    return
                sr_c = int(takes_objs[0].sr)
                comp_audio, comp_log = comp_vocal_takes_by_regions([t.audio for t in takes_objs], sr_c, regions)
                if bool(payload.get("apply_to_lead", True)):
                    takes_objs[0].audio = comp_audio.copy()
                    takes_objs[0].role = "vocal_lead"
                peak = float(np.max(np.abs(comp_audio))) + 1e-12
                norm = comp_audio * (0.88 / peak) if peak > 0.88 else comp_audio
                pcm = (np.clip(norm.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr_c)
                    wf.writeframes(pcm.tobytes())
                self._send_json({
                    "lead_name": takes_objs[0].name,
                    "log": comp_log,
                    "audio_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                })
                return

            if path == "/api/vocal/analyze_repairs":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Analiz için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                rep = analyze_vocal_repair_hotspots(
                    target_stem,
                    sib_thresh=float(payload.get("sib_thresh", 0.55)),
                    plo_thresh=float(payload.get("plo_thresh", 0.65)),
                    breath_thresh=float(payload.get("breath_thresh", 0.38)),
                )
                self._send_json(rep)
                return

            if path == "/api/vocal/preview_chain":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                if not v_names:
                    self._send_json({"detail": "Ön-dinleme için vokal kanalı bulunamadı."}, status=400)
                    return
                target_name = str(payload.get("stem_name") or v_names[0])
                target_stem = next((s for s in stems_list if s.name == target_name), None) or next((s for s in stems_list if s.name == v_names[0]), None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                sr = int(target_stem.sr)
                n_tot = target_stem.audio.shape[1]
                win_len = min(n_tot, int(8.0 * sr))
                # Pick loudest 8-sec window
                best_s = 0
                if n_tot > win_len:
                    step = max(1, int(0.5 * sr))
                    best_e = -1.0
                    mono_p = 0.5 * (target_stem.audio[0] + target_stem.audio[1])
                    for st_i in range(0, n_tot - win_len, step):
                        en = float(np.mean(mono_p[st_i : st_i + win_len] ** 2))
                        if en > best_e:
                            best_e = en
                            best_s = st_i
                slice_raw = target_stem.audio[:, best_s : best_s + win_len].copy()
                tmp_stem = AudioStem(name=target_stem.name, filename=target_stem.filename, sr=sr, audio=slice_raw.copy(), role=target_stem.role)
                analysis = sess.get("analysis")
                key_str = str(payload.get("key") or (getattr(analysis, "key", None) if analysis else None) or "C minor")
                bpm_val = float(payload.get("bpm") or (getattr(analysis, "bpm", None) if analysis else None) or 130.0)
                _p_vcfg = dict(payload.get("vocal_settings") or {})
                if float(_p_vcfg.get("vocal_debleed", 0.0)) > 0.03:
                    _non_v = [b for b in stems_list if b.role not in ("vocal_lead", "vocal_double", "vocal_harmony", "vocal_adlib") and not b.diagnostics.is_empty]
                    if _non_v:
                        _b_sl = np.zeros((2, win_len), dtype=np.float64)
                        for _nb in _non_v:
                            _end_b = min(_nb.audio.shape[1], best_s + win_len)
                            if _end_b > best_s:
                                _b_sl[:, : _end_b - best_s] += _nb.audio[:, best_s:_end_b]
                        _p_vcfg["beat_ref_audio"] = _b_sl
                v_logs = process_vocal_recording_chain(tmp_stem, bpm=bpm_val, key_str=key_str, vocal_settings=_p_vcfg)

                def _to_wav_b64(arr2):
                    peak = float(np.max(np.abs(arr2))) + 1e-12
                    norm = arr2 * (0.88 / peak) if peak > 0.88 else arr2
                    pcm = (np.clip(norm.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        wf.setnchannels(2)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(pcm.tobytes())
                    return base64.b64encode(buf.getvalue()).decode("ascii")

                self._send_json({
                    "stem_name": tmp_stem.name,
                    "role": tmp_stem.role,
                    "start_sec": round(best_s / float(sr), 2),
                    "duration_sec": round(win_len / float(sr), 2),
                    "before_b64": _to_wav_b64(slice_raw),
                    "after_b64": _to_wav_b64(tmp_stem.audio),
                    "telemetry": getattr(tmp_stem, "vocal_telemetry", {}),
                    "logs": v_logs,
                })
                return

            if path == "/api/vocal/note_audio":
                import base64, io, wave
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                req_roles = payload.get("stem_roles") or {}
                if isinstance(req_roles, dict) and req_roles:
                    for _sr_st in stems_list:
                        if _sr_st.name in req_roles and str(req_roles[_sr_st.name]).strip():
                            _sr_st.role = str(req_roles[_sr_st.name]).strip()
                v_info = analyze_vocal_presence(stems_list)
                v_names = v_info.get("vocal_stems") or []
                target_name = str(payload.get("stem_name") or (v_names[0] if v_names else ""))
                target_stem = next((s for s in stems_list if s.name == target_name), None) or (stems_list[0] if stems_list else None)
                if target_stem is None:
                    self._send_json({"detail": "Vokal kanalı bulunamadı."}, status=404)
                    return
                sr = int(target_stem.sr)
                s_i = max(0, int(float(payload.get("start_sec", 0.0)) * sr))
                e_i = min(target_stem.audio.shape[1], max(s_i + int(0.12 * sr), int(float(payload.get("end_sec", 0.5)) * sr)))
                seg = target_stem.audio[:, s_i:e_i].copy()
                peak = float(np.max(np.abs(seg))) + 1e-12
                seg = seg * min(1.0, 0.85 / peak)
                pcm = (np.clip(seg.T, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
                self._send_json({"wav_b64": base64.b64encode(buf.getvalue()).decode("ascii")})
                return

            if path == "/api/project/export_dsproj":
                import io, zipfile
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                project_meta = payload.get("project_meta") or {}
                sess = _get_session(session_id)
                stems_list = sess.get("stems") or []
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr("project_meta.json", json.dumps(project_meta, ensure_ascii=False, indent=2))
                    up_dir = os.path.join(str(sess["dir"]), "uploads")
                    if os.path.isdir(up_dir):
                        for fn in os.listdir(up_dir):
                            fp = os.path.join(up_dir, fn)
                            if os.path.isfile(fp):
                                zf.write(fp, os.path.join("stems", fn))
                    if sess.get("reference_path") and os.path.isfile(str(sess["reference_path"])):
                        zf.write(str(sess["reference_path"]), os.path.join("reference", os.path.basename(str(sess["reference_path"]))))
                data_bytes = buf.getvalue()
                pname = str(project_meta.get("name") or "Distorted_Proje").strip().replace(" ", "_")
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{pname}.dsproj"')
                self.send_header("Content-Length", str(len(data_bytes)))
                self.end_headers()
                self.wfile.write(data_bytes)
                return

            if path == "/api/project/import_dsproj":
                import io, zipfile
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                if not parsed["files"]:
                    self._send_json({"detail": ".dsproj dosyası bulunamadı."}, status=400)
                    return
                session_id = uuid.uuid4().hex[:12]
                sess = _get_session(session_id)
                up_dir = os.path.join(str(sess["dir"]), "uploads")
                ref_dir = os.path.join(str(sess["dir"]), "reference")
                os.makedirs(up_dir, exist_ok=True)
                os.makedirs(ref_dir, exist_ok=True)
                project_meta = {}
                loaded: List[AudioStem] = []
                with zipfile.ZipFile(io.BytesIO(parsed["files"][0]["data"]), "r") as zf:
                    if "project_meta.json" in zf.namelist():
                        project_meta = json.loads(zf.read("project_meta.json").decode("utf-8"))
                    for member in zf.namelist():
                        if member.startswith("stems/") and not member.endswith("/"):
                            fn = os.path.basename(member)
                            dest = os.path.join(up_dir, fn)
                            with open(dest, "wb") as out_f:
                                out_f.write(zf.read(member))
                            audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                            st = AudioStem(name=os.path.splitext(fn)[0], filename=fn, audio=audio, sr=sr)
                            st.diagnostics.original_sr = orig_sr
                            st.diagnostics.original_bit_depth = orig_bd
                            loaded.append(st)
                        elif member.startswith("reference/") and not member.endswith("/"):
                            fn = os.path.basename(member)
                            dest = os.path.join(ref_dir, fn)
                            with open(dest, "wb") as out_f:
                                out_f.write(zf.read(member))
                            sess["reference_path"] = dest
                prepared = prepare_stems(loaded)
                req_roles = (project_meta.get("stem_roles") or {})
                for _st_p in prepared:
                    if _st_p.name in req_roles:
                        _st_p.role = str(req_roles[_st_p.name])
                analysis = analyze_musical_features(prepared)
                refine_vocal_subroles(prepared)
                promote_single_beat_stem(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                self._send_json({
                    "session_id": session_id,
                    "stem_count": len(prepared),
                    "stems": [{"name": s.name, "role": s.role} for s in prepared],
                    "bpm": analysis.bpm,
                    "key": analysis.key,
                    "vocal_info": vocal_info,
                    "project_meta": project_meta,
                })
                return

            if path == "/api/append_stem":
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                session_id = parsed["fields"].get("session_id", "")
                if not session_id or not parsed["files"]:
                    self._send_json({"detail": "session_id ve ses dosyası gerekli."}, status=400)
                    return
                sess = _get_session(session_id)
                upload_dir = os.path.join(str(sess["dir"]), "raw_stems")
                os.makedirs(upload_dir, exist_ok=True)
                existing = list(sess.get("stems") or [])
                for fitem in parsed["files"]:
                    safe_name = os.path.basename(fitem["filename"] or f"mic_vocal_{uuid.uuid4().hex[:6]}.wav")
                    dest = os.path.join(upload_dir, safe_name)
                    with open(dest, "wb") as out_f:
                        out_f.write(fitem["data"])
                    audio, sr, orig_sr, orig_bd = load_audio_64bit(dest)
                    stem = AudioStem(name=os.path.splitext(safe_name)[0], filename=safe_name, audio=audio, sr=sr, role="vocal_lead")
                    stem.diagnostics.original_sr = orig_sr
                    stem.diagnostics.original_bit_depth = orig_bd
                    existing.append(stem)
                prepared = prepare_stems(existing)
                analysis = analyze_musical_features(prepared)
                vocal_info = analyze_vocal_presence(prepared)
                sess["stems"] = prepared
                sess["analysis"] = analysis
                self._send_json({
                    "session_id": session_id,
                    "stem_count": len(prepared),
                    "stems": [{"name": s.name, "role": s.role} for s in prepared],
                    "vocal_info": vocal_info,
                })
                return

            if path == "/api/batch_master":
                ct = self.headers.get("Content-Type", "")
                parsed = _parse_multipart(ct, self._read_body())
                session_id = parsed["fields"].get("session_id", "") or uuid.uuid4().hex[:10]
                genre = parsed["fields"].get("genre", "trap")
                output_mode = parsed["fields"].get("output_mode", "streaming_master")
                if not parsed["files"]:
                    self._send_json({"detail": "Toplu mastering için en az 2 parça yükleyin."}, status=400)
                    return
                sess = _get_session(session_id)
                batch_dir = os.path.join(str(sess["dir"]), "batch_album")
                os.makedirs(batch_dir, exist_ok=True)
                zip_path = os.path.join(batch_dir, f"album_master_{genre}.zip")
                results_meta = []
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    for fitem in parsed["files"]:
                        safe_name = os.path.basename(fitem["filename"] or f"track_{uuid.uuid4().hex[:5]}.wav")
                        in_p = os.path.join(batch_dir, "in_" + safe_name)
                        with open(in_p, "wb") as wf:
                            wf.write(fitem["data"])
                        aud, sr, _, _ = load_audio_64bit(in_p)
                        m_aud, m_st, _ = master_bus_process(aud, sr, genre=genre, output_mode=output_mode)
                        out_name = os.path.splitext(safe_name)[0] + "_MASTER_24bit.wav"
                        out_p = os.path.join(batch_dir, out_name)
                        save_wav(out_p, m_aud, sr, bit_depth=24)
                        zf.write(out_p, arcname=out_name)
                        results_meta.append({"file": out_name, "lufs": m_st.get("integrated_lufs"), "tp": m_st.get("true_peak_dbtp")})
                sess["last_batch_zip"] = zip_path
                self._send_json({"session_id": session_id, "count": len(results_meta), "tracks": results_meta, "batch_url": f"/api/export/{session_id}?kind=batch"})
                return

            if path == "/api/override_analysis":
                payload = json.loads(self._read_body().decode("utf-8"))
                sid = str(payload.get("session_id") or "")
                sess = _get_session(sid)
                stems_list = sess.get("stems") or []
                analysis = sess.get("analysis")
                if analysis is None and stems_list:
                    analysis = analyze_musical_features(stems_list)
                    sess["analysis"] = analysis
                if analysis is not None:
                    _apply_manual_analysis_override(analysis, stems_list, payload.get("bpm"), payload.get("key"))
                    self._send_json({"bpm": analysis.bpm, "key": analysis.key, "pitch_808_in_key": analysis.pitch_808_in_key})
                else:
                    self._send_json({"bpm": payload.get("bpm"), "key": payload.get("key")})
                return

            if path == "/api/mix":
                payload = json.loads(self._read_body().decode("utf-8"))
                valid_fields = set(MixRequest.__dataclass_fields__.keys())
                req = MixRequest(**{k: v for k, v in payload.items() if k in valid_fields})
                result = _run_automix(req)
                self._send_json(result)
                return

            if path == "/api/ai_mix_assistant":
                payload = json.loads(self._read_body().decode("utf-8"))
                stems_meta = list(payload.get("stems") or [])
                genre = str(payload.get("genre") or "trap")
                plan = generate_ai_mix_assistant_plan(stems_meta, genre=genre)
                pushed_daw = 0
                for mv in plan["stem_moves"]:
                    for inst_id, inst in DAW_LIVE_INSTANCES.items():
                        if str(inst.get("channel_name", "")).lower() == mv["name"].lower() or inst.get("plugin_mode") == "bus_hub":
                            DAW_REMOTE_COMMANDS[inst_id] = {
                                "gain_db": mv["gain_db"],
                                "pan": mv["pan"],
                                "width": mv["width"],
                                "hpf_hz": mv["hpf_hz"],
                            }
                            pushed_daw += 1
                plan["pushed_to_daw_count"] = pushed_daw
                self._send_json(plan)
                return

            if path == "/api/daw/push_back_to_daw":
                payload = json.loads(self._read_body().decode("utf-8"))
                session_id = str(payload.get("session_id") or "")
                sess = _get_session(session_id)
                out_root = os.path.join(get_default_bridge_dir(APP_DATA_DIR), f"DistortedStudio_Processed_{time.strftime('%Y%m%d_%H%M%S')}")
                os.makedirs(out_root, exist_ok=True)
                copied = []
                for key in ("last_master_path", "last_raw_path", "last_markers_path", "last_pdf_path"):
                    fp = sess.get(key)
                    if fp and os.path.exists(str(fp)):
                        dst = os.path.join(out_root, os.path.basename(str(fp)))
                        shutil.copy2(str(fp), dst)
                        copied.append(os.path.basename(dst))
                for st in (sess.get("stems") or []):
                    fn = f"Stem_{st.name}_{st.role}.wav"
                    save_wav(os.path.join(out_root, fn), st.audio, st.sr)
                    copied.append(fn)
                open_folder_in_os(out_root)
                self._send_json({"status": "ok", "output_dir": out_root, "files": copied})
                return

            if path == "/api/ai_revise":
                payload = json.loads(self._read_body().decode("utf-8"))
                msg = str(payload.get("message", ""))
                cur_macros = dict(payload.get("macros") or {})
                cur_gains = dict(payload.get("stem_gains") or {})
                res = _interpret_ai_revision(msg, cur_macros, cur_gains)
                DNA.update_from_choice(res["macros"])
                self._send_json(res)
                return

            if path == "/api/billing/checkout":
                payload = json.loads(self._read_body().decode("utf-8"))
                provider = str(payload.get("provider", "iyzico")).lower()
                plan = str(payload.get("plan", "pro_monthly"))
                if plan not in ("pro_monthly", "pro_yearly"):
                    plan = "pro_monthly"
                auth_st = _get_auth_status(refresh=False)
                email = str(payload.get("email") or auth_st.get("email") or "")
                env_url = os.environ.get("STRIPE_CHECKOUT_URL" if provider == "stripe" else "IYZICO_CHECKOUT_URL", "").strip()
                import hashlib
                chk_id = "chk_" + hashlib.sha256(f"{provider}:{plan}:{email}:{time.time()}".encode()).hexdigest()[:16]
                self._send_json({
                    "provider": provider,
                    "plan": plan,
                    "checkout_id": chk_id,
                    "checkout_url": env_url or None,
                    "mode": "live_redirect" if env_url else "sandbox_instant",
                    "amount_display": "249 ₺/ay" if plan == "pro_monthly" else "1.940 ₺/yıl (%35 İndirim)",
                })
                return

            if path == "/api/billing/webhook":
                import hashlib
                payload = json.loads(self._read_body().decode("utf-8"))
                expected_sec = os.environ.get("BILLING_WEBHOOK_SECRET", "").strip()
                sig = self.headers.get("X-Webhook-Secret") or self.headers.get("Stripe-Signature") or str(payload.get("secret") or "")
                sandbox_ok = (not PRODUCTION_STRICT) and bool(str(payload.get("sandbox_verify", "")))
                if not sandbox_ok and (not expected_sec or not hmac.compare_digest(sig, expected_sec)):
                    self._send_json({"detail": "Geçersiz veya yetkisiz webhook imzası."}, status=403)
                    return
                plan = str(payload.get("plan", "pro_monthly"))
                if plan not in ("pro_monthly", "pro_yearly"):
                    plan = "pro_monthly"
                sess_auth = _load_auth_session()
                uid = str(payload.get("user_id") or sess_auth.get("user_id") or "")
                at = str(sess_auth.get("access_token") or "")
                days = 365 if plan == "pro_yearly" else 30
                exp_iso = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
                if uid and at:
                    _supabase_request("PATCH", f"/rest/v1/user_plans?user_id=eq.{urllib.parse.quote(uid)}", body={"plan": plan, "expires_at": exp_iso}, access_token=at)
                if sess_auth.get("user_id") == uid or not uid:
                    sess_auth["plan"] = plan
                    sess_auth["verified_at"] = int(time.time())
                    _save_auth_session(sess_auth)
                lic = "DS-PRO-" + hashlib.sha256(f"{uid}:{plan}:{exp_iso}".encode()).hexdigest()[:8].upper()
                self._send_json({"status": "upgraded", "plan": plan, "expires_at": exp_iso, "license_key": lic})
                return

            if path == "/api/billing/activate_license":
                payload = json.loads(self._read_body().decode("utf-8"))
                lic = str(payload.get("license_key") or "").strip()
                ok_lic, lic_meta, lic_err = verify_signed_license_token(lic)
                if not ok_lic:
                    self._send_json({"detail": lic_err, "device_hwid": get_device_hwid()}, status=403)
                    return
                plan = str(lic_meta.get("plan") or "pro_monthly")
                sess_auth = _load_auth_session()
                uid = str(sess_auth.get("user_id") or "")
                at = str(sess_auth.get("access_token") or "")
                exp_ts = int(lic_meta.get("exp") or 0)
                exp_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat() if exp_ts > 0 else (datetime.now(timezone.utc) + timedelta(days=365 if plan == "pro_yearly" else 30)).isoformat()
                if uid and at:
                    _supabase_request("PATCH", f"/rest/v1/user_plans?user_id=eq.{urllib.parse.quote(uid)}", body={"plan": plan, "expires_at": exp_iso}, access_token=at)
                sess_auth["plan"] = plan
                sess_auth["verified_at"] = int(time.time())
                _save_auth_session(sess_auth)
                self._send_json({"status": "activated", "plan": plan, "auth": _get_auth_status(refresh=False)})
                return

            if path == "/api/colab/take":
                import time as _tm
                payload = json.loads(self._read_body().decode("utf-8"))
                code = str(payload.get("code") or "").strip().upper()
                if not code:
                    self._send_json({"detail": "Oda kodu gerekli."}, status=400)
                    return
                room = COLAB_ROOMS.setdefault(code, {"code": code, "events": [], "members": [], "takes": []})
                takes = room.setdefault("takes", [])
                tid = f"take_{int(_tm.time()*1000)}"
                take_obj = {
                    "id": tid,
                    "sender": str(payload.get("sender") or "Vokalist"),
                    "filename": str(payload.get("filename") or f"Remote_Vocal_{tid}.wav"),
                    "role": str(payload.get("role") or "vocal_lead"),
                    "audio_b64": str(payload.get("audio_b64") or ""),
                    "duration_sec": float(payload.get("duration_sec") or 0.0),
                    "ts": _tm.time(),
                }
                takes.append(take_obj)
                if len(takes) > 12:
                    room["takes"] = takes[-12:]
                room.setdefault("events", []).append({
                    "senderId": str(payload.get("senderId") or "remote"),
                    "sender": take_obj["sender"],
                    "kind": "remote_take",
                    "data": {"id": tid, "filename": take_obj["filename"], "role": take_obj["role"], "duration_sec": take_obj["duration_sec"]},
                    "ts": _tm.time(),
                })
                self._send_json({"ok": True, "take_id": tid})
                return

            if path == "/api/colab/room":
                payload = json.loads(self._read_body().decode("utf-8"))
                code = str(payload.get("code", "")).strip().upper()
                if not code:
                    self._send_json({"detail": "Oda kodu gerekli."}, status=400)
                    return
                pin = str(payload.get("pin") or "").strip()
                action = str(payload.get("action") or "").strip()
                if code not in COLAB_ROOMS:
                    room = COLAB_ROOMS.setdefault(code, {"code": code, "pin": pin, "events": [], "members": []})
                else:
                    room = COLAB_ROOMS[code]
                    room_pin = str(room.get("pin") or "").strip()
                    if action == "create" and pin:
                        room["pin"] = pin
                    elif room_pin and pin != room_pin:
                        self._send_json({"detail": "Oda PIN kodu hatalı! Lütfen doğru PIN girin."}, status=403)
                        return
                ev = payload.get("event")
                if isinstance(ev, dict):
                    ev["ts"] = time.time()
                    room["events"].append(ev)
                    room["events"] = room["events"][-80:]
                member = str(payload.get("member") or "").strip()
                if member and member not in room["members"]:
                    room["members"].append(member)
                _save_colab_rooms()
                self._send_json({k: v for k, v in room.items() if k != "pin"})
                return

            if path == "/api/dna/choose":
                macros = json.loads(self._read_body().decode("utf-8"))
                updated = DNA.update_from_choice(macros)
                self._send_json({"status": "learned", "producer_dna": updated})
                return

            if path == "/api/dna/reject":
                ct = self.headers.get("Content-Type", "")
                body = self._read_body()
                if "multipart/form-data" in ct:
                    parsed = _parse_multipart(ct, body)
                    param_key = parsed["fields"].get("param_key", "")
                    param_delta = float(parsed["fields"].get("param_delta", "0.1"))
                else:
                    qs = urllib.parse.parse_qs(body.decode("utf-8"))
                    param_key = qs.get("param_key", [""])[0]
                    param_delta = float(qs.get("param_delta", ["0.1"])[0])
                updated = DNA.penalize_parameter(param_key, param_delta)
                self._send_json({"status": "reverted_and_learned", "producer_dna": updated})
                return

            self._send_json({"detail": "Not found"}, status=404)
        except ValueError as exc:
            self._send_json({"detail": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"detail": f"Sunucu hatasi: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[AutoMix] {self.address_string()} - {format % args}")


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    ThreadingHTTPServer.allow_reuse_address = True
    server = None
    for p_try in range(port, port + 10):
        try:
            server = ThreadingHTTPServer((host, p_try), AutoMixHandler)
            port = p_try
            break
        except OSError:
            continue
    if server is None:
        server = ThreadingHTTPServer((host, 0), AutoMixHandler)
        port = int(server.server_address[1])
    url = f"http://localhost:{port}" if host in ("127.0.0.1", "0.0.0.0") else f"http://{host}:{port}"
    print("=" * 54)
    print("Distorted Studio (Pydroid 3 / Standart Sunucu)")
    print(f"Tarayicinizda su adresi acin: {url}")
    print("Durdurmak icin Ctrl+C veya Pydroid durdur tusuna basin.")
    print("=" * 54)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatildi.")
        server.server_close()


if __name__ == "__main__":
    main()
