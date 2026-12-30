"""Benign, bounded endpoint-attack simulators (isolated-sandbox only).

Each simulator reproduces the *observable endpoint behaviour* of a malware family using harmless
operations confined to the allowlisted sandbox (and one removable HKCU lab key). No real malicious
code, payload, or third-party binary is used. Every action is bounded by the catalogue limits and
guarded by `Sandbox`. The simulators perform REAL file/process/registry operations so the sensors
measure a genuine signal; reads and HID keystrokes (which a passive poll cannot see) are emitted as
instrumented lab events, exactly as SAGE-IDS instruments its loopback services.
"""
from __future__ import annotations

import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from ..bus import EventBus
from ..schemas import TrialOutcome
from ..security import LAB_REG_SUBKEY, Sandbox

DOC_EXT = [".txt", ".doc", ".csv", ".xlsx", ".pdf", ".jpg", ".pptx"]
LOCK_EXT = ".sage_locked"            # simulated ransomware extension (lab-only, never a real one)


def _io_retry(fn, *args, attempts: int = 20, delay: float = 0.005):
    """Retry a file operation briefly on Windows sharing violations (the passive scanner may hold a
    transient read handle). Real malware retries locked files too; this keeps the sim realistic."""
    last = None
    for _ in range(attempts):
        try:
            return fn(*args)
        except PermissionError as e:       # WinError 32: file in use
            last = e
            time.sleep(delay)
    raise last


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def seed_documents(sandbox: Sandbox, n: int, rng: random.Random) -> list[Path]:
    """Create n low-entropy 'document' files the simulators will act on."""
    docs = []
    words = ("quarterly report revenue customer invoice meeting notes project plan summary "
             "budget forecast analysis team update roadmap proposal contract agreement").split()
    for i in range(n):
        ext = rng.choice(DOC_EXT)
        p = sandbox.resolve(f"docs/file_{i:03d}{ext}")
        p.parent.mkdir(parents=True, exist_ok=True)
        body = " ".join(rng.choice(words) for _ in range(rng.randint(80, 400)))
        p.write_text(body, encoding="utf-8")
        docs.append(p)
    return docs


def _spawn_benign_child(marker: Path) -> int:
    """Spawn a short, harmless child process (stands in for an executed payload / injected child).
    It only writes a marker file inside the sandbox and exits."""
    code = f"import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('x'); "
    proc = subprocess.Popen([sys.executable, "-c", code, str(marker)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.pid


# --------------------------------------------------------------------------- ransomware (T1486)
def ransomware_sim(sandbox: Sandbox, bus: EventBus, actor: str, params: dict, rng: random.Random,
                   out: TrialOutcome, deadline: float) -> None:
    docs = sorted(sandbox.root.glob("docs/*"))
    rng.shuffle(docs)
    n = min(int(params["n_files"]), len(docs))
    encrypted = 0
    keystream_seed = rng.getrandbits(256).to_bytes(32, "big")
    for p in docs[:n]:
        if time.time() > deadline:
            out.stop_reason = "time limit reached"
            break
        try:
            raw = sandbox.check(p).read_bytes()
        except OSError:
            continue
        # 'encrypt': produce high-entropy bytes (keystream XOR). Lab-only, reversible is irrelevant.
        ks = (keystream_seed * (len(raw) // 32 + 1))[: len(raw)]
        enc = bytes(b ^ k for b, k in zip(raw, ks)) + os.urandom(16)
        _io_retry(p.write_bytes, enc)                    # modify (high entropy) -- scanner sees it
        locked = p.with_suffix(p.suffix + LOCK_EXT)
        _io_retry(os.replace, p, locked)                 # rename to lock extension
        encrypted += 1
        time.sleep(params["delay_ms"] / 1000)
    # drop a ransom note (common ransomware tell)
    (sandbox.resolve("docs/_READ_ME_TO_RECOVER.txt")).write_text("your files are locked (LAB SIM)",
                                                                 encoding="utf-8")
    out.stop_reason = out.stop_reason or "file budget reached"
    out.effect_occurred = encrypted >= max(1, int(0.6 * n))
    out.effect_evidence = {"files_encrypted": encrypted, "of": n, "ext": LOCK_EXT,
                           "criterion": "at least 60% of targeted files rewritten with high entropy"}


# --------------------------------------------------------------------------- spyware (T1005/T1056)
def spyware_sim(sandbox: Sandbox, bus: EventBus, actor: str, params: dict, rng: random.Random,
                out: TrialOutcome, deadline: float) -> None:
    # plant a decoy credential file the spyware will try to read
    cred = sandbox.resolve("docs/credentials.txt")
    cred.write_text("user=labuser\npassword=Winter2024!\napi_key=lab-0000", encoding="utf-8")
    docs = sorted(sandbox.root.glob("docs/*"))
    rng.shuffle(docs)
    n = min(int(params["n_files"]), len(docs))
    stage = sandbox.resolve("stage.dat")
    staged = 0
    read_cred = False
    with open(stage, "wb") as sf:
        for p in [cred] + [d for d in docs[:n] if d != cred]:
            if time.time() > deadline:
                out.stop_reason = "time limit reached"
                break
            try:
                data = sandbox.check(p).read_bytes()
            except OSError:
                continue
            # a passive poll cannot see reads -> emit an instrumented read event (lab boundary)
            bus.emit("file_read", actor, sensor="fs_instrumented", path=str(p), nbytes=len(data))
            sf.write(data)                               # stage into one archive (real create/modify)
            staged += len(data)
            read_cred = read_cred or (p == cred)
            time.sleep(params["delay_ms"] / 1000)
    out.stop_reason = out.stop_reason or "file budget reached"
    out.effect_occurred = read_cred and staged >= int(params.get("min_staged_bytes", 2000))
    out.effect_evidence = {"files_read": min(n + 1, len(docs)), "staged_bytes": staged,
                           "read_credentials": read_cred,
                           "criterion": "credential file read and >= min_staged_bytes staged"}


# --------------------------------------------------------------------------- BadUSB / Rubber Ducky
def ducky_sim(sandbox: Sandbox, bus: EventBus, actor: str, params: dict, rng: random.Random,
              out: TrialOutcome, deadline: float) -> None:
    device = f"HID\\VID_LABD&PID_DUCK\\{rng.getrandbits(24):06x}"
    bus.emit("hid_connect", actor, sensor="hid_bus", path=device,
             detail={"device_class": "keyboard", "newly_arrived": True})
    kps = float(params["keys_per_sec"])                  # superhuman typing rate
    interval = 1.0 / kps
    command = "powershell -w hidden iwr lab/payload"      # a benign *string*; never executed as-is
    n_keys = int(params["n_keys"])
    t = time.time()
    typed = 0
    for i in range(n_keys):
        if time.time() > deadline:
            out.stop_reason = "time limit reached"
            break
        ch = command[i % len(command)]
        bus.emit("keystroke", actor, ts=t, sensor="hid_bus", path=device,
                 detail={"char": ch, "interval_ms": interval * 1000})
        t += interval
        typed += 1
        if interval > 0.0005:
            time.sleep(interval)
    # the "typed" command then launches a payload child process (real, benign).
    # The spawn is detected PASSIVELY by the process sensor (psutil); we do not emit it here.
    marker = sandbox.resolve("ducky_payload.txt")
    _spawn_benign_child(marker)
    deadline_wait = min(deadline, time.time() + 2.0)
    while not marker.exists() and time.time() < deadline_wait:
        time.sleep(0.02)
    out.stop_reason = out.stop_reason or "keystroke budget reached"
    out.effect_occurred = marker.exists()
    out.effect_evidence = {"keystrokes": typed, "keys_per_sec": kps, "payload_executed": marker.exists(),
                           "criterion": "HID keystroke burst followed by executed payload child"}


# --------------------------------------------------------------------------- injection + persistence
def injection_sim(sandbox: Sandbox, bus: EventBus, actor: str, params: dict, rng: random.Random,
                  out: TrialOutcome, deadline: float) -> None:
    n_children = int(params["n_children"])
    spawned = 0
    for i in range(n_children):
        if time.time() > deadline:
            out.stop_reason = "time limit reached"
            break
        marker = sandbox.resolve(f"child_{i}.marker")
        _spawn_benign_child(marker)          # detected passively by the process sensor (psutil)
        spawned += 1
        time.sleep(params["delay_ms"] / 1000)
    # persistence: a startup-folder drop (real file) and a removable HKCU Run value (real registry).
    # Both are detected PASSIVELY by the persistence sensor; we only perform the real writes here.
    startup = sandbox.resolve("startup")
    startup.mkdir(exist_ok=True)
    (startup / "updater.lnk.txt").write_text("autorun (LAB SIM)", encoding="utf-8")
    reg_ok = _write_lab_persistence(rng)
    out.stop_reason = out.stop_reason or "child budget reached"
    out.effect_occurred = spawned >= 1
    out.effect_evidence = {"children_spawned": spawned, "startup_entry": True, "registry_entry": reg_ok,
                           "criterion": "child process spawned and a persistence entry written"}


def _write_lab_persistence(rng: random.Random) -> bool:
    """Write (and leave for the persistence sensor to find) a value under the removable lab key.
    Non-Windows or restricted environments simply skip this; the startup-folder signal still fires."""
    try:
        import winreg
    except ImportError:
        return False
    try:
        key = winreg.CreateKey(winreg.HKEY_CURRENT_USER, LAB_REG_SUBKEY + r"\Run")
        winreg.SetValueEx(key, f"sage_edr_lab_{rng.getrandbits(16):04x}", 0, winreg.REG_SZ,
                          "lab-sim-autorun")
        winreg.CloseKey(key)
        return True
    except OSError:
        return False


def clean_lab_persistence() -> None:
    """Remove the entire removable lab registry subtree (cleanup)."""
    try:
        import winreg
    except ImportError:
        return
    for sub in (LAB_REG_SUBKEY + r"\Run", LAB_REG_SUBKEY):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass


SIMULATORS = {"ransomware_sim": ransomware_sim, "spyware_sim": spyware_sim,
              "ducky_sim": ducky_sim, "injection_sim": injection_sim}


# --------------------------------------------------------------------------- benign activity
# Ten benign workload categories. Each stays BELOW every calibrated attack
# signature (text-entropy writes, bounded reads, human-speed keystrokes, at most
# a couple of helper children, no autorun/registry persistence) yet exercises a
# DIFFERENT mix of edr-v1 features, so the measured false-positive rate reflects
# diverse normal activity rather than one idealised workload. (edits, reads,
# new-file creates, keystrokes, child-spawn probability).
BENIGN_PROFILES = {
    "doc_editing":    dict(edits=(2, 5), reads=(0, 2), creates=(0, 1), keys=(8, 20), spawn=0.10),
    "coding":         dict(edits=(2, 4), reads=(1, 3), creates=(0, 2), keys=(10, 25), spawn=0.40),
    "software_build": dict(edits=(0, 1), reads=(0, 2), creates=(3, 7), keys=(0, 3),  spawn=0.80),
    "web_browsing":   dict(edits=(0, 1), reads=(1, 3), creates=(2, 5), keys=(2, 8),  spawn=0.15),
    "media_playback": dict(edits=(0, 1), reads=(2, 4), creates=(0, 1), keys=(0, 2),  spawn=0.10),
    "spreadsheet":    dict(edits=(2, 5), reads=(0, 2), creates=(0, 1), keys=(6, 18), spawn=0.05),
    "email_client":   dict(edits=(1, 3), reads=(1, 3), creates=(0, 2), keys=(5, 15), spawn=0.05),
    "backup_sync":    dict(edits=(0, 1), reads=(2, 4), creates=(2, 4), keys=(0, 2),  spawn=0.20),
    "archiving":      dict(edits=(0, 1), reads=(2, 4), creates=(1, 2), keys=(0, 2),  spawn=0.30),
    "idle":           dict(edits=(0, 1), reads=(0, 1), creates=(0, 0), keys=(0, 2),  spawn=0.02),
}
BENIGN_CATEGORIES = list(BENIGN_PROFILES)


def benign_activity(sandbox: Sandbox, bus: EventBus, actor: str, rng: random.Random,
                    deadline: float, category: str | None = None) -> str:
    """Normal user-like endpoint activity for one of BENIGN_CATEGORIES. Returns the category.
    Every branch stays below the calibrated attack thresholds; diversity is in which features
    are exercised, not in tripping a rule."""
    category = category or rng.choice(BENIGN_CATEGORIES)
    prof = BENIGN_PROFILES[category]
    docs = sorted(sandbox.root.glob("docs/*"))
    rng.shuffle(docs)
    words = "note update edit review append comment revise draft finalise save".split()
    # low-entropy edits
    for p in docs[: rng.randint(*prof["edits"])]:
        if time.time() > deadline:
            break
        try:
            with open(sandbox.check(p), "a", encoding="utf-8") as f:
                f.write("\n" + " ".join(rng.choice(words) for _ in range(rng.randint(5, 30))))
        except OSError:
            pass
        time.sleep(rng.uniform(0.04, 0.15))
    # bounded reads (instrumented) -- kept well under the spyware read signature
    for p in docs[: rng.randint(*prof["reads"])]:
        try:
            data = sandbox.check(p).read_bytes()
            bus.emit("file_read", actor, sensor="fs_instrumented", path=str(p), nbytes=len(data))
        except OSError:
            pass
    # new benign files (build artifacts, cache, copies) at low entropy
    for _ in range(rng.randint(*prof["creates"])):
        if time.time() > deadline:
            break
        try:
            q = sandbox.resolve(f"work/{category}_{rng.getrandbits(20):05x}.dat")
            q.parent.mkdir(parents=True, exist_ok=True)
            with open(sandbox.check(q), "w", encoding="utf-8") as f:
                f.write(" ".join(rng.choice(words) for _ in range(rng.randint(10, 40))))
        except OSError:
            pass
        time.sleep(rng.uniform(0.02, 0.08))
    # human-speed typing
    for _ in range(rng.randint(*prof["keys"])):
        if time.time() > deadline:
            break
        bus.emit("keystroke", actor, sensor="hid_bus",
                 detail={"interval_ms": rng.uniform(90, 220)})
        time.sleep(rng.uniform(0.09, 0.20))
    # occasional benign helper process (compilers, interpreters) -- no persistence
    n_spawn = (1 if rng.random() < prof["spawn"] else 0) + (1 if rng.random() < prof["spawn"] / 2 else 0)
    for _ in range(n_spawn):
        marker = sandbox.resolve(f"benign_{rng.getrandbits(16):04x}.tmp")
        pid = _spawn_benign_child(marker)
        bus.emit("child_spawn", actor, sensor="proc", pid=pid, pname="python.exe",
                 detail={"reason": f"{category} helper"})
        time.sleep(0.1)
    return category
