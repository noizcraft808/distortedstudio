"""
Distorted Studio - Commercial Security Shield
- Hardware-Bound Device Fingerprint (HWID)
- Encrypted & HMAC-Signed Local Session Vault (prevents JSON/file tampering)
- Asymmetric Ed25519 / Cryptographic License Token Verification (DS1.<payload>.<sig>)
- Anti-Debug & Runtime Integrity Tamper Detection
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import platform
import sys
import time
import uuid
from typing import Any, Dict, Optional, Tuple

PRODUCTION_STRICT = os.environ.get("DISTORTED_DEV_MODE", "0") != "1"

# Split/obfuscated Ed25519 public key (replace with your production public key hex when issuing DS1 tokens)
_PK_PARTS = (
    "d75a980182b10ab7",
    "d54b45c9869d5506",
    "4540f773d3192d0c",
    "b1600988735b79f8",
)
_VAULT_SALT = b"DS_APEX_QUANTUM_HWID_VAULT_v420"


def get_device_hwid() -> str:
    """Compute a deterministic hardware-bound SHA-256 fingerprint for this device."""
    parts = [
        platform.system(),
        platform.machine(),
        platform.node(),
        str(uuid.getnode()),
        os.environ.get("PROCESSOR_IDENTIFIER", ""),
        os.environ.get("COMPUTERNAME", os.environ.get("HOSTNAME", "")),
    ]
    raw = "|".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:32].upper()


def detect_debugger_or_tamper() -> Optional[str]:
    """Detect active Python debuggers, trace hooks, or inspection flags."""
    if sys.gettrace() is not None:
        return "trace_hook_detected"
    suspicious_env = ("PYTHONINSPECT", "PYDEVD_LOAD_VALUES_ASYNC", "PYCHARM_HOSTED", "DEBUGPY_PROCESS_PID")
    for env_k in suspicious_env:
        if os.environ.get(env_k):
            return f"env_{env_k.lower()}"
    return None


def _derive_vault_key() -> bytes:
    hwid = get_device_hwid().encode("ascii")
    return hashlib.pbkdf2_hmac("sha256", hwid, _VAULT_SALT, 12000, dklen=32)


def seal_session_vault(data: Dict[str, Any]) -> bytes:
    """Encrypt & HMAC-authenticate session payload bound to this device's HWID."""
    key = _derive_vault_key()
    plain = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    nonce = os.urandom(16)
    stream = bytearray()
    ctr = 0
    while len(stream) < len(plain):
        block = hashlib.sha256(key + nonce + ctr.to_bytes(4, "big")).digest()
        stream.extend(block)
        ctr += 1
    cipher = bytes(a ^ b for a, b in zip(plain, stream[: len(plain)]))
    mac = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
    envelope = base64.urlsafe_b64encode(nonce + mac + cipher)
    return b"DSV2:" + envelope


def unseal_session_vault(raw_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Verify HMAC & decrypt HWID-bound session vault. Rejects tampered or copied files."""
    if not raw_bytes:
        return None
    if not raw_bytes.startswith(b"DSV2:"):
        # Legacy plaintext JSON rejected in strict mode to prevent manual plan editing
        return None
    try:
        blob = base64.urlsafe_b64decode(raw_bytes[5:].strip())
        if len(blob) < 48:
            return None
        nonce, mac, cipher = blob[:16], blob[16:48], blob[48:]
        key = _derive_vault_key()
        expected_mac = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected_mac):
            return None
        stream = bytearray()
        ctr = 0
        while len(stream) < len(cipher):
            block = hashlib.sha256(key + nonce + ctr.to_bytes(4, "big")).digest()
            stream.extend(block)
            ctr += 1
        plain = bytes(a ^ b for a, b in zip(cipher, stream[: len(cipher)]))
        obj = json.loads(plain.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def verify_signed_license_token(token: str) -> Tuple[bool, Dict[str, Any], str]:
    """
    Verify an asymmetric Ed25519-signed license token: DS1.<payload_b64>.<sig_b64>
    Payload JSON fields: {"plan": "pro_monthly"|"pro_yearly", "exp": unix_ts, "hwid": optional_hwid, "uid": "..."}
    """
    t = str(token or "").strip()
    if not t.startswith("DS1."):
        return False, {}, "Geçersiz lisans formatı. Sunucu imzalı DS1 lisans anahtarı gereklidir."
    parts = t.split(".")
    if len(parts) != 3:
        return False, {}, "Bozuk lisans anahtarı yapısı."
    _, p_b64, s_b64 = parts
    try:
        pad_p = p_b64 + "=" * (-len(p_b64) % 4)
        pad_s = s_b64 + "=" * (-len(s_b64) % 4)
        payload_bytes = base64.urlsafe_b64decode(pad_p)
        sig_bytes = base64.urlsafe_b64decode(pad_s)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return False, {}, "Lisans verisi çözümlenemedi."

    # 1. Verify Ed25519 asymmetric signature
    pub_hex = "".join(_PK_PARTS)
    verified = False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        pk.verify(sig_bytes, payload_bytes)
        verified = True
    except ImportError:
        return False, {}, "Kriptografik doğrulama modülü (cryptography) eksik."
    except Exception:
        verified = False

    if not verified:
        return False, {}, "Lisans imzası geçersiz veya kurcalanmış."

    # 2. Expiration check
    exp = int(payload.get("exp") or 0)
    if exp > 0 and time.time() > exp:
        return False, {}, "Lisans süreniz dolmuş."

    # 3. Optional Hardware ID binding check
    bound_hwid = str(payload.get("hwid") or "").strip().upper()
    if bound_hwid and bound_hwid != get_device_hwid():
        return False, {}, "Bu lisans başka bir cihaza kilitlidir."

    plan = str(payload.get("plan") or "pro_monthly")
    if plan not in ("pro_monthly", "pro_yearly"):
        plan = "pro_monthly"
    return True, {"plan": plan, "exp": exp, "hwid": get_device_hwid(), "uid": payload.get("uid", "")}, "OK"
