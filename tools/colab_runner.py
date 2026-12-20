"""Colab autopilot: Claude's experiments run on this T4 without anyone pressing buttons (round 11).

Started by colab_autopilot.ipynb. Every 30 s it fetches the branch `colab-jobs` of this repository. Each file
jobs/<id>.sh there without a result yet is run once, in name order:

    bash jobs/<id>.sh      (working folder /content/dotc; environment JOB_ID, OUT = folder for result files,
                            REPO = /content/dotc; time limit from a line "# timeout: <seconds>", default 1 h)

Its log (stdout + stderr), a status.json and every file the job wrote to $OUT are pushed to the branch
`colab-results`, folder <id>/. heartbeat.json on that branch says what the runner is doing (updated when a
job starts or ends, and every 20 minutes when idle). A file named STOP on colab-jobs ends the loop.

Safety: it runs only files from this repository's colab-jobs branch, which only the repository owner (and
Claude, through the owner's GitHub connection) can push to. The GitHub token (Colab secret GH_TOKEN) is used only
for git push to this repository, is never printed, and is not passed to the jobs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_SLUG = "AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track"
CODE = Path(os.environ.get("REPO", "/content/dotc"))
LOOP = Path("/content/loop")
OUTS = Path("/content/out")
POLL_S = 30
HEARTBEAT_S = 20 * 60
MAX_FILE_MB = 50
TOKEN = os.environ.get("GH_TOKEN", "")
if not TOKEN:
    try:                                   # works when run inside the notebook kernel (%run)
        from google.colab import userdata
        TOKEN = userdata.get("GH_TOKEN") or ""
    except Exception:
        TOKEN = ""
URL = f"https://x-access-token:{TOKEN}@github.com/{REPO_SLUG}.git"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact(s: str) -> str:
    return s.replace(TOKEN, "***") if TOKEN else s


def git(args: str, cwd: Path, check: bool = True) -> str:
    r = subprocess.run(f"git {args}", cwd=cwd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(redact(f"git {args}: {r.stderr.strip()[-400:]}"))
    return r.stdout


def gpu_name() -> str:
    r = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True,
                       text=True)
    return r.stdout.strip() or "no GPU"


def setup():
    assert TOKEN, "No GitHub token: add the Colab secret GH_TOKEN (see the first cell) and allow notebook access."
    LOOP.mkdir(parents=True, exist_ok=True)
    for name, branch in (("jobs", "colab-jobs"), ("results", "colab-results")):
        d = LOOP / name
        if d.exists():
            shutil.rmtree(d)
        git(f"clone -q --branch {branch} --single-branch {URL} {d}", LOOP)
        git('config user.name "Colab autopilot (T4)"', d)
        git('config user.email "AdityaRanjanSinha@users.noreply.github.com"', d)


def push_results(message: str):
    res = LOOP / "results"
    git("add -A", res)
    if not git("status --porcelain", res).strip():
        return
    git(f'commit -q -m "{message}"', res)
    for attempt in range(5):
        try:
            git("push -q origin HEAD:colab-results", res)
            return
        except RuntimeError as e:
            print("push failed, retrying:", e)
            time.sleep(5 * (attempt + 1))
            git("pull -q --rebase origin colab-results", res, check=False)
    print("could not push results; they stay in", res)


def heartbeat(state: str, job: str | None = None):
    hb = dict(time=now(), state=state, job=job, gpu=gpu_name())
    (LOOP / "results" / "heartbeat.json").write_text(json.dumps(hb, indent=1))
    push_results(f"heartbeat: {state}" + (f" {job}" if job else ""))


def done_ids() -> set[str]:
    return {p.parent.name for p in (LOOP / "results").glob("*/status.json")}


def timeout_of(job: Path) -> int:
    m = re.search(r"^#\s*timeout:\s*(\d+)", job.read_text(), re.M)
    return int(m.group(1)) if m else 3600


def run(job: Path):
    jid = job.stem
    out = OUTS / jid
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    limit = timeout_of(job)
    print(f"[{now()}] job {jid} started (limit {limit} s)", flush=True)
    heartbeat("running", jid)
    env = {k: v for k, v in os.environ.items() if k != "GH_TOKEN"}
    env.update(JOB_ID=jid, OUT=str(out), REPO=str(CODE), PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(out / "log.txt", "w") as log:
        p = subprocess.Popen(["bash", str(job)], cwd=CODE, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            rc = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = "timeout"
    secs = round(time.time() - t0, 1)
    commit = git("rev-parse --short HEAD", CODE, check=False).strip()
    dest = LOOP / "results" / jid
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    skipped = []
    for f in out.rglob("*"):
        if f.is_file():
            if f.stat().st_size > MAX_FILE_MB * 2 ** 20:
                skipped.append(str(f.relative_to(out)))
                continue
            target = dest / f.relative_to(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    status = dict(id=jid, rc=rc, seconds=secs, ended=now(), gpu=gpu_name(), code_commit=commit,
                  skipped_large_files=skipped)
    (dest / "status.json").write_text(json.dumps(status, indent=1))
    push_results(f"result {jid}: rc={rc}, {secs} s")
    print(f"[{now()}] job {jid} finished: rc={rc}, {secs} s", flush=True)


def main():
    setup()
    print(f"[{now()}] autopilot running on {gpu_name()}. Leave this tab open; stop with the stop button.",
          flush=True)
    heartbeat("idle")
    last_hb = time.time()
    while True:
        jobs = LOOP / "jobs"
        try:
            git("fetch -q origin colab-jobs", jobs)
            git("reset -q --hard origin/colab-jobs", jobs)
        except RuntimeError as e:
            print("fetch failed (will retry):", e, flush=True)
            time.sleep(POLL_S)
            continue
        if (jobs / "STOP").exists():
            heartbeat("stopped")
            print(f"[{now()}] STOP found: autopilot ends.")
            return
        done = done_ids()
        pending = sorted(p for p in (jobs / "jobs").glob("*.sh") if p.stem not in done)
        if pending:
            run(pending[0])
            last_hb = time.time()
            continue
        if time.time() - last_hb > HEARTBEAT_S:
            heartbeat("idle")
            last_hb = time.time()
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
