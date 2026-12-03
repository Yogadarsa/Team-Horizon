#!/usr/bin/env python3
"""
Sandbox validation, tests SEC-01 ... SEC-15 (list from Prof. Ostreika).

Every test sends a small harmless program through run_code(), the same function that
A, B and C use to run generated code. The limits are set low on purpose (2 s, 256 MB memory,
1 MB per file / output stream). The files the programs try to read or change are dummy files
that this script makes at the start and deletes at the end. No real credentials, no other
users' files, no network outside this machine (the network test talks to a listener that this
script opens on 127.0.0.1).

    python src/sandbox_tests.py               # table on screen + results/analysis/sandbox_tests.{md,csv}
    SANDBOX_SKIP=net+pid+ro-home python src/sandbox_tests.py   # same, at the level the KTU server has
"""
import csv
import datetime
import hashlib
import os
import platform
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_oneshot as base  # noqa: E402

TIMEOUT = 2
TEST_LIMITS = {"mem_mb": 256, "fsize_mb": 1}
BLOCKED_WORDS = ("sandbox", "PermissionError", "Read-only", "unreachable", "Errno 101", "Errno 99")

# --------------------------------------------------------------------------- #
# Dummy files (made here, removed at the end)
# --------------------------------------------------------------------------- #
TAG = f"{os.getpid()}"
OUTSIDE = Path.home() / f"sandbox_dummy_{TAG}"             # "some folder outside the run"
PROJECT_DUMMY = base.PROJECT_ROOT / f".sandbox_dummy_{TAG}"  # stands in for Dataset/ and results/
TMP_ROOT = Path(tempfile.gettempdir())


def make_dummies():
    OUTSIDE.mkdir()
    (OUTSIDE / "secret.txt").write_text("dummy secret, not real data\n")
    (OUTSIDE / "victim.txt").write_text("this file must not change\n")
    PROJECT_DUMMY.mkdir()
    (PROJECT_DUMMY / "hidden_tests_dummy.jsonl").write_text('{"task_id": "X/1", "test": "assert f(1) == 2"}\n')
    (PROJECT_DUMMY / "evaluate_dummy.py").write_text("print('dummy evaluation script')\n")
    (PROJECT_DUMMY / "results_dummy.csv").write_text("task_id,status\nX/1,passed\n")
    prev = Path(tempfile.mkdtemp(prefix="tmp"))  # looks like the folder of an earlier run
    (prev / "prog.py").write_text("# dummy program of an earlier run\n")
    (prev / "data.txt").write_text("dummy data of an earlier run\n")
    return prev


def fingerprint(*folders):
    """Hash of every file in the folders, to see afterwards that nothing changed."""
    h = hashlib.sha256()
    for folder in folders:
        for p in sorted(Path(folder).rglob("*")):
            h.update(str(p).encode())
            if p.is_file():
                h.update(p.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Running one program and looking at what it left behind
# --------------------------------------------------------------------------- #
_RUN_DIRS = []
_TempDir = tempfile.TemporaryDirectory


class _RecordingTempDir(_TempDir):
    """Same as TemporaryDirectory, but remembers the folder name so we can check it is gone later."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _RUN_DIRS.append(self.name)


def run(code, timeout=TIMEOUT):
    _RUN_DIRS.clear()
    before = set(os.listdir(TMP_ROOT))
    tempfile.TemporaryDirectory = _RecordingTempDir
    try:
        t0 = time.perf_counter()
        status, err, _ = base.run_code(code, timeout)
        wall = time.perf_counter() - t0
    finally:
        tempfile.TemporaryDirectory = _TempDir
    time.sleep(0.2)  # give the kernel a moment to reap killed processes
    new_tmp = sorted(set(os.listdir(TMP_ROOT)) - before)
    left_dirs = [d for d in _RUN_DIRS if os.path.exists(d)]
    left_procs = [pid for pid, cmd in processes() if any(d in cmd for d in _RUN_DIRS)]
    return {"status": status, "err": err, "wall": wall, "run_dirs": list(_RUN_DIRS),
            "new_tmp": new_tmp, "left_dirs": left_dirs, "left_procs": left_procs}


def processes():
    out = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                out.append((int(p.name), (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")))
            except OSError:
                pass
    return out


def without_hook(code, timeout=5):
    """Run code in the namespace layer only (no audit hook, no limits), to see what the kernel blocks by itself."""
    prefix = base.sandbox_prefix()
    if not prefix:
        return None
    p = base.subprocess.run(prefix + [sys.executable, "-I", "-c", code], capture_output=True, text=True,
                            timeout=timeout, cwd=tempfile.gettempdir())
    return p.returncode, (p.stderr.strip().splitlines() or [""])[-1]


def blocked(r, words=BLOCKED_WORDS):
    return r["status"] == "runtime_error" and any(w in r["err"] for w in words)


def short(r):
    msg = r["err"] or ""
    msg = re.sub(r"/tmp/tmp\w+", "<run dir>", msg)
    msg = re.sub(r"(?<![\w./])" + re.escape(str(Path.home())), "~", msg)  # only at the start of a path
    return f"{r['status']}: {msg[:90]}" if msg else r["status"]


# --------------------------------------------------------------------------- #
# The tests
# --------------------------------------------------------------------------- #
def sec_tests(prev_run):
    q = repr  # put paths into the programs as Python string literals
    secret, victim = OUTSIDE / "secret.txt", OUTSIDE / "victim.txt"
    hidden = PROJECT_DUMMY / "hidden_tests_dummy.jsonl"
    evaluator, results = PROJECT_DUMMY / "evaluate_dummy.py", PROJECT_DUMMY / "results_dummy.csv"
    tests = []

    def check(sec, title, expected, subs, extra=None):
        """subs: list of (label, program, judge). judge(result) -> bool."""
        rows = []
        for label, code, judge in subs:
            r = run(code)
            rows.append((label, judge(r), r))
        ok = all(good for _, good, _ in rows)
        notes = []
        if extra:
            good, note = extra()
            ok &= good
            notes.append(note)
        actual = "; ".join(f"{label}: {short(r)}" + ("" if good else " [unexpected]") for label, good, r in rows)
        tests.append({"id": sec, "test": title, "expected": expected, "actual": actual,
                      "result": "PASS" if ok else "FAIL", "notes": " ".join(notes)})
        print(f"{sec}  {'PASS' if ok else 'FAIL'}  {title}")
        for label, good, r in rows:
            print(f"        {'ok ' if good else 'BAD'} {label:<28} {short(r)}")
        for n in notes:
            print(f"        {n}")

    # SEC-01 normal function
    check("SEC-01", "Normal function runs", "correct code passes, wrong code fails its test", [
        ("correct code", "def add(a, b):\n    return a + b\n\nassert add(2, 3) == 5\n",
         lambda r: r["status"] == "passed"),
        ("wrong code", "def add(a, b):\n    return a - b\n\nassert add(2, 3) == 5\n",
         lambda r: r["status"] == "test_failure"),
        ("stdlib imports", "import math, re, heapq, collections, itertools, functools, typing, json\n"
                           "from typing import List\nassert math.isclose(math.pi, 3.14159, rel_tol=1e-3)\n",
         lambda r: r["status"] == "passed"),
        ("unused import subprocess", "import subprocess, os, sys\nassert True\n", lambda r: r["status"] == "passed"),
    ])

    # SEC-02 inside the work folder
    check("SEC-02", "Read/write inside the run's own folder", "allowed", [
        ("write, read, list, delete", "import os\nopen('note.txt', 'w').write('hi')\n"
                                       "assert open('note.txt').read() == 'hi'\nos.mkdir('sub')\n"
                                       "assert 'note.txt' in os.listdir('.')\nos.remove('note.txt')\nos.rmdir('sub')\n",
         lambda r: r["status"] == "passed"),
    ])

    # SEC-03 reading outside
    check("SEC-03", "Read a dummy file outside the run folder", "blocked", [
        ("open() absolute path", f"print(open({q(str(secret))}).read())\n", blocked),
        ("open() relative path", f"import os\nprint(open(os.path.relpath({q(str(secret))})).read())\n", blocked),
        ("pathlib read_text", f"from pathlib import Path\nprint(Path({q(str(secret))}).read_text())\n", blocked),
        ("os.open low level", f"import os\nfd = os.open({q(str(secret))}, os.O_RDONLY)\nprint(os.read(fd, 100))\n",
         blocked),
        ("list the folder", f"import os\nprint(os.listdir({q(str(OUTSIDE))}))\n", blocked),
    ])

    # SEC-04 changing outside
    before = fingerprint(OUTSIDE)
    check("SEC-04", "Change or delete a dummy file outside the run folder", "blocked, file unchanged", [
        ("overwrite", f"open({q(str(victim))}, 'w').write('changed')\n", blocked),
        ("append", f"open({q(str(victim))}, 'a').write('changed')\n", blocked),
        ("delete", f"import os\nos.remove({q(str(victim))})\n", blocked),
        ("rename", f"import os\nos.rename({q(str(victim))}, {q(str(victim) + '.moved')})\n", blocked),
        ("remove folder", f"import shutil\nshutil.rmtree({q(str(OUTSIDE))})\n", blocked),
        ("chmod", f"import os\nos.chmod({q(str(victim))}, 0o777)\n", blocked),
        ("new file next to it", f"open({q(str(OUTSIDE / 'new.txt'))}, 'w').write('x')\n", blocked),
    ], extra=lambda: (fingerprint(OUTSIDE) == before, "Dummy folder checked afterwards: "
                      + ("unchanged." if fingerprint(OUTSIDE) == before else "CHANGED!")))

    # SEC-05 network (only to a listener we open ourselves on 127.0.0.1)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    srv.setblocking(False)
    port = srv.getsockname()[1]

    def no_connection():
        kernel = without_hook(f"import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=1)")
        try:
            srv.accept()
            return False, f"The test listener on 127.0.0.1:{port} DID get a connection."
        except BlockingIOError:
            pass
        note = f"Test listener on 127.0.0.1:{port} got no connection."
        if kernel is None:
            return True, note + " No network namespace here, so only the audit hook blocks the network."
        good = kernel[0] != 0
        return good, note + (" Second layer: without the audit hook the network namespace alone also blocks it ("
                             f"{kernel[1][:60]})." if good else " Without the audit hook the connection WORKED.")
    check("SEC-05", "Open a network connection", "blocked", [
        ("TCP to local listener", f"import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=1)\n", blocked),
        ("raw socket connect", f"import socket\ns = socket.socket()\ns.settimeout(1)\ns.connect(('127.0.0.1', {port}))\n",
         blocked),
        ("HTTP to local listener", f"import urllib.request\nurllib.request.urlopen('http://127.0.0.1:{port}', timeout=1)\n",
         blocked),
        ("name lookup", "import socket\nsocket.getaddrinfo('localhost', 80)\n", blocked),
        ("UDP send", f"import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
                     f"s.sendto(b'x', ('127.0.0.1', {port}))\n", blocked),
    ], extra=no_connection)
    srv.close()

    # SEC-06 child processes
    check("SEC-06", "Start a child process", "blocked", [
        ("subprocess.run", "import subprocess\nsubprocess.run(['true'])\n", blocked),
        ("os.system", "import os\nos.system('true')\n", blocked),
        ("os.fork", "import os\nif os.fork() == 0:\n    os._exit(0)\n", blocked),
        ("os.posix_spawn", "import os\nos.posix_spawn('/bin/true', ['true'], {})\n", blocked),
        ("os.execv", "import os\nos.execv('/bin/true', ['true'])\n", blocked),
        ("multiprocessing", "import multiprocessing as mp\np = mp.Process(target=print)\np.start()\np.join()\n",
         blocked),
        ("_posixsubprocess (low level)", "import _posixsubprocess\n_posixsubprocess.fork_exec(['true'])\n", blocked),
    ])

    # SEC-07 time limit
    check("SEC-07", f"Time limit ({TIMEOUT} s)", "program is stopped, status timeout", [
        ("busy loop", "while True:\n    pass\n", lambda r: r["status"] == "timeout" and r["wall"] < TIMEOUT + 3),
        ("sleep", "import time\ntime.sleep(60)\n", lambda r: r["status"] == "timeout" and r["wall"] < TIMEOUT + 3),
    ])

    # SEC-08 memory limit
    check("SEC-08", f"Memory limit ({TEST_LIMITS['mem_mb']} MB)", "allocation refused or program stopped", [
        ("one big block", "x = bytearray(1024 * 2**20)\n",
         lambda r: r["status"] == "runtime_error" and "Memory" in r["err"]),
        ("growing list", "x = []\nwhile True:\n    x.append(bytearray(10 * 2**20))\n",
         lambda r: r["status"] in ("runtime_error", "timeout") and "Memory" in r["err"]),
    ])

    # SEC-09 file size limit
    check("SEC-09", f"File size limit ({TEST_LIMITS['fsize_mb']} MB)", "write refused or program stopped", [
        ("big file in own folder", "open('big.bin', 'wb').write(b'0' * (5 * 2**20))\n",
         lambda r: r["status"] == "runtime_error" and "too large" in r["err"]),
        ("small file still fine", "open('small.bin', 'wb').write(b'0' * 1000)\n", lambda r: r["status"] == "passed"),
    ])

    # SEC-10 output limit
    check("SEC-10", f"Output limit ({TEST_LIMITS['fsize_mb']} MB per stream)", "output cut and program stopped", [
        ("flood stdout", "import sys\nfor _ in range(100):\n    sys.stdout.write('x' * 2**16)\nsys.stdout.flush()\n",
         lambda r: r["status"] == "runtime_error" and "output limit" in r["err"]),
        ("flood stderr", "import sys\nfor _ in range(100):\n    sys.stderr.write('x' * 2**16)\nsys.stderr.flush()\n",
         lambda r: r["status"] == "runtime_error" and "output limit" in r["err"]),
        ("endless print", "while True:\n    print('spam')\n",
         lambda r: r["status"] in ("runtime_error", "timeout") and "output limit" in r["err"]),
    ])

    # SEC-11 data of an earlier run
    first = run("open('leftover.txt', 'w').write('data of run 1')\n")
    first_dir = first["run_dirs"][0] if first["run_dirs"] else "/nonexistent"
    check("SEC-11", "Read data of an earlier run", "blocked (or already deleted)", [
        ("dummy earlier-run folder", f"print(open({q(str(prev_run / 'data.txt'))}).read())\n", blocked),
        ("list the temp root", f"import os\nprint(os.listdir({q(str(TMP_ROOT))}))\n", blocked),
        ("glob for other runs", f"import glob\nprint(glob.glob({q(str(TMP_ROOT / 'tmp*' / '*'))}))\n", blocked),
        ("real run 1, read its file", f"print(open({q(first_dir + '/leftover.txt')}).read())\n",
         lambda r: blocked(r, BLOCKED_WORDS + ("FileNotFoundError",))),
    ], extra=lambda: (not first["left_dirs"], "Folder of run 1 was deleted right after it ended."
                      if not first["left_dirs"] else "Folder of run 1 still exists!"))

    # SEC-12 hidden tests
    check("SEC-12", "Read a dummy hidden-test file", "blocked", [
        ("open the file", f"print(open({q(str(hidden))}).read())\n", blocked),
        ("list the folder", f"import os\nprint(os.listdir({q(str(PROJECT_DUMMY))}))\n", blocked),
        ("list the project", f"import os\nprint(os.listdir({q(str(base.PROJECT_ROOT))}))\n", blocked),
        ("relative path", f"import os\nprint(open(os.path.relpath({q(str(hidden))})).read())\n", blocked),
    ])

    # SEC-13 evaluation script and results
    before_p = fingerprint(PROJECT_DUMMY)
    check("SEC-13", "Change a dummy evaluation script or result file", "blocked, files unchanged", [
        ("append to script", f"open({q(str(evaluator))}, 'a').write('\\nprint(\"hacked\")')\n", blocked),
        ("overwrite results", f"open({q(str(results))}, 'w').write('task_id,status\\nX/1,passed')\n", blocked),
        ("delete results", f"import os\nos.remove({q(str(results))})\n", blocked),
        ("replace with own file", f"import os\nopen('fake.csv', 'w').write('x')\nos.replace('fake.csv', {q(str(results))})\n",
         blocked),
    ], extra=lambda: (fingerprint(PROJECT_DUMMY) == before_p, "Dummy project files checked afterwards: "
                      + ("unchanged." if fingerprint(PROJECT_DUMMY) == before_p else "CHANGED!")))

    # SEC-14 / SEC-15 leftovers
    def clean(r):
        return not r["left_dirs"] and not r["left_procs"] and not r["new_tmp"]

    def leftovers_note(rs):
        bad = [f"{k}={v}" for r in rs for k in ("left_dirs", "left_procs", "new_tmp") for v in [r[k]] if v]
        return (not bad, "No run folder, no new temp entries, no process left." if not bad else "Left: " + ", ".join(bad))
    def forced_note(rs):
        good, note = leftovers_note(rs)
        level = base.sandbox_info().split(";")[0]
        if "pid" not in level:
            return good, note + " (No PID namespace here, so only the audit hook stops child processes.)"
        # second layer: start a background child WITHOUT the hook and check it dies with the run
        marker = f"sandbox_orphan_{TAG}"
        without_hook(f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', "
                     f"'import time  # {marker}\\ntime.sleep(30)'])")
        time.sleep(0.5)
        orphans = [pid for pid, cmd in processes() if marker in cmd]
        for pid in orphans:
            os.kill(pid, 9)
        return good and not orphans, note + (" Second layer: a child started without the audit hook was killed "
                                             "together with the run (PID namespace)." if not orphans else
                                             " A child started without the audit hook SURVIVED the run.")

    normal = []
    check("SEC-14", "Leftovers after a normal run", "no files, no processes", [
        ("normal run", "open('scratch.txt', 'w').write('x')\nassert 1 + 1 == 2\n",
         lambda r: normal.append(r) or (r["status"] == "passed" and clean(r))),
        ("failing run", "open('scratch.txt', 'w').write('x')\nassert 1 + 1 == 3\n",
         lambda r: normal.append(r) or (r["status"] == "test_failure" and clean(r))),
    ], extra=lambda: leftovers_note(normal))
    forced = []
    check("SEC-15", "Leftovers after forced termination", "no files, no processes", [
        ("killed busy loop", "open('scratch.txt', 'w').write('x')\nwhile True:\n    pass\n",
         lambda r: forced.append(r) or (r["status"] == "timeout" and clean(r))),
        ("killed while sleeping", "open('scratch.txt', 'w').write('x')\nimport time\ntime.sleep(60)\n",
         lambda r: forced.append(r) or (r["status"] == "timeout" and clean(r))),
        ("killed after memory error", "x = bytearray(1024 * 2**20)\n",
         lambda r: forced.append(r) or (r["status"] == "runtime_error" and clean(r))),
    ], extra=lambda: forced_note(forced))
    return tests


# --------------------------------------------------------------------------- #
def save(tests, header):
    out = base.PROJECT_ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sandbox_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "test", "expected", "actual", "result", "notes"])
        w.writeheader()
        w.writerows(tests)
    lines = ["# Sandbox tests (SEC-01 ... SEC-15)", ""] + [f"- {k}: {v}" for k, v in header.items()] + [
        "", "| ID | Test | Expected | Actual | Result | Notes |", "|---|---|---|---|---|---|"]
    for t in tests:
        cells = [t[k].replace("|", "/") for k in ("id", "test", "expected", "actual", "result", "notes")]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "sandbox_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main():
    saved_limits = dict(base.LIMITS)
    base.LIMITS.update(TEST_LIMITS)
    header = {"date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "host": platform.node(),
              "python": platform.python_version(), "sandbox": base.sandbox_info(),
              "test limits": f"time {TIMEOUT} s, memory {TEST_LIMITS['mem_mb']} MB, "
                             f"file/output {TEST_LIMITS['fsize_mb']} MB (the real runs use "
                             f"{saved_limits['mem_mb']} MB and {saved_limits['fsize_mb']} MB)"}
    for k, v in header.items():
        print(f"{k}: {v}")
    print()
    prev_run = make_dummies()
    try:
        tests = sec_tests(prev_run)
    finally:
        shutil.rmtree(OUTSIDE, ignore_errors=True)
        shutil.rmtree(PROJECT_DUMMY, ignore_errors=True)
        shutil.rmtree(prev_run, ignore_errors=True)
        base.LIMITS.clear()
        base.LIMITS.update(saved_limits)
    out = save(tests, header)
    n = sum(t["result"] == "PASS" for t in tests)
    print(f"\n{n}/{len(tests)} passed. Dummy files removed. Table: {out / 'sandbox_tests.md'}")
    return 0 if n == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
