"""Run RFD0201 checks sequentially and keep one record per Runner invocation."""
from collections import defaultdict
import argparse
import re
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import time

ROOT = Path(__file__).resolve().parents[5]
HERE = ROOT / ".scratch/rfd0201"
BIN = ROOT / "apps/runner/bin/Release"
SPEED = "90_perf/12_exp_step_per_sec"
GROUP = "38_agent_top_episode/"
WARMUP = 4096
END = WARMUP + 200000

def measure_metrics(path):
    rows = {}
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            rec = json.loads(line)
            if not all(key in rec for key in ("tag", "step", "value", "type")):
                continue
            tag = rec["tag"]
            if tag != SPEED and not tag.startswith(GROUP):
                continue
            value = rec["value"]
            if isinstance(value, (int, float)) and math.isfinite(value):
                rows.setdefault(tag, []).append((int(rec["step"]), value))
    return rows

def read_run_metrics(folder, name, smoke):
    # Runner の実効設定と、自動終了イベントが書いたログで規定 step の完走を確認する。
    app = json.loads((folder / "json/app.json").read_text(encoding="utf-8-sig"))["data"]
    expected_end = 8192 if smoke else END
    if int(app["exp_exit_step"]) != expected_end or int(app["train_exit_step"]) > 0:
        raise ValueError(f"{name}: unexpected stop conditions")
    run_log = (folder / (name + ".log")).read_text(encoding="utf-8-sig")
    if "[I] Stop training requested. Exiting." not in run_log:
        raise ValueError(f"{name}: no automatic stop event")
    rows = measure_metrics(folder / "metrics.jsonl")
    readings = [(step, value) for step, value in rows.get(SPEED, []) if WARMUP < step <= END]
    if not smoke and [step for step, _ in readings] != list(range(WARMUP + 2048, END + 1, 2048)):
        raise ValueError(f"{name}: incomplete throughput interval")
    speeds = [value for _, value in readings]
    active = [value for step, value in rows.get(GROUP + "03_lb_active", []) if WARMUP < step <= END]
    def last(tag):
        values = [value for step, value in rows.get(GROUP + tag, []) if step <= expected_end]
        return values[-1] if values else None
    return dict(speed_samples=len(speeds), speed=median(speeds) if speeds else None,
                active=len(active), count=last("11_count"), replaced=last("15_replaced"),
                tags={key: len(values) for key, values in rows.items()})


def run(case, workspace, batch, label, game, baseline_exe, check_only):
    baseline = case == "A"
    upper = case not in ("A", "B")
    smoke = case in ("atari", "dropmerge")
    atari = case != "dropmerge"
    name = f"tmp_rfd0201_{label}_{case}_{batch}"
    folder = ROOT / "data/workspaces" / workspace / "runs" / name
    # 再検査では過去の終了コードを使い、速度と指標は実 Run から読み直す。
    if check_only:
        saved = json.loads((HERE / (name + ".json")).read_text(encoding="utf-8"))
        return dict(saved, **read_run_metrics(folder, name, smoke))
    if folder.exists():
        raise RuntimeError(f"existing results: {folder}")
    # 同一のベース設定に、比較条件ごとの違いだけを重ねる。
    exe = baseline_exe if baseline else BIN / "AnetRLRunner.exe"
    args = [str(exe), "--workspace", workspace, "app.$=app.batchrun>P1",
            f"app.run_name={name}", "app.save_agent_on_close=false", "run.seed=201",
            "run.train.num_envs=" + ("16" if smoke else "128"),
            "app.exp_exit_step=" + str(8192 if smoke else END),
            "DefaultDQNAgent.learner.replay_capacity=" + ("16384" if smoke else "262144"),
            "DefaultDQNAgent.learner.replay_batch_size=128", "DefaultDQNAgent.learner.replay_ratio=1",
            "DefaultDQNAgent.learner.update_warmup_steps=" + str(512 if smoke else WARMUP),
            "DefaultDQNAgent.reward_scaler.use_dynamic_scaling=false",
            "DefaultDQNAgent.reward_scaler.use_auto_post_scale=false",
            "DefaultDQNAgent.learner.munchausen.enabled=false",
            "metrics.scalar.$=metrics.scalar.@min" + (">metrics.scalar.@top_episode" if upper else ""),
            "metrics.scalar.[90_perf/12_exp_step_per_sec]=exp_step_per_sec @train $runner $exp_step interval:2048"]
    if atari:
        args += ["run.$=run.@v5_iqn_impala_x2", f"E1.game={game}", "AtariEnv.episodic_life=true",
                 "AtariEnv.fire_reset=true"]
    else:
        args += ["DropMergeEnv.max_step=32", "DropMergeEnv.reward.no_drop=0", "DropMergeEnv.reward.noop=0"]
    if upper:
        args += ["DefaultDQNAgent.learner.top_episode.enabled=true",
                 "DefaultDQNAgent.learner.top_episode.td.mode=none",
                 "DefaultDQNAgent.learner.top_episode.lower_bound.enabled=true",
                 "DefaultDQNAgent.learner.top_episode.episodes=" + ("2" if smoke else "16"),
                 "DefaultDQNAgent.learner.top_episode.max_episode_length=" + ("256" if smoke else "16384")]
        if not atari:
            args += ["DefaultDQNAgent.learner.top_episode.truncation_mode=terminal"]
    elif not baseline:
        args += ["DefaultDQNAgent.learner.top_episode.enabled=false"]
    # 標準出力を保存して起動し、終了コードと実測ファイルを Run ごとに記録する。
    log = HERE / (name + ".log")
    print("START", name, time.strftime("%H:%M:%S"), flush=True)
    with log.open("xb") as output:
        result = subprocess.run(args, cwd=ROOT / "apps/runner", stdout=output, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    record = dict(name=name, case=case, exit=result.returncode, args=args)
    if result.returncode == 0:
        record.update(read_run_metrics(folder, name, smoke))
    (HERE / (name + ".json")).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("END", name, time.strftime("%H:%M:%S"), {k:v for k,v in record.items() if k not in ("name","args")}, flush=True)
    return record

def match_episodes(workspace, name):
    path = ROOT / "data/workspaces" / workspace / "runs" / name / (name + ".log")
    ends = defaultdict(list)
    last_number = defaultdict(int)
    admissions = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        end = re.search(r"\[V\] env\.\[train\]\.\[(\d+)\]: .*?\bepisode_count=(\d+)\b", line)
        if end:
            lane, number = map(int, end.groups())
            if number != last_number[lane] + 1:
                raise ValueError(f"{name}: lane {lane} episode {number}, expected {last_number[lane] + 1}")
            last_number[lane] = number
            ends[lane, number].append(line)
        admitted = re.search(r"\[V\] Top episode (admitted|replaced): source_lane=(\d+) episode_count=(\d+)", line)
        if admitted:
            admissions.append((tuple(map(int, admitted.groups()[1:])), line))
    assert admissions and len({key[0] for key in ends}) > 1, name
    assert len({key for key, _ in admissions}) == len(admissions), name
    for key, _ in admissions:
        assert len(ends[key]) == 1, (name, key, ends[key])
    # ログを読んだ順に lane 内の連番を確認済み。採用しなかった回の重複も検出できる。
    key, example = admissions[0]
    print(name, "ends", len(ends), "lanes", len({key[0] for key in ends}), "admissions", len(admissions),
          "replacements", sum("Top episode replaced:" in line for _, line in admissions))
    print(ends[key][0])
    print(example)

def validate_performance(records):
    if any(not rec["speed_samples"] or rec["speed"] is None for rec in records):
        raise ValueError("Missing throughput records")
    speeds = {case: [r["speed"] for r in records if r["case"] == case] for case in "ABC"}
    if any(len(values) < 3 for values in speeds.values()):
        raise ValueError("Expected three completed runs per condition")
    enabled = [r for r in records if r["case"] == "C"]
    for r in enabled:
        if r["count"] != 16 or not r["replaced"] or r["active"] < 1:
            raise ValueError(f"Missing activity or replacements in {r['name']}")
    for tag in ("01_lb_loss", "02_lb_loss_ema", "03_lb_active", "04_lb_active_ema", "13_return_min", "14_return_max"):
        if not enabled[0]["tags"].get(GROUP + tag):
            raise ValueError("Missing performance metric: " + tag)
    before, disabled, after = (median(speeds[c]) for c in "ABC")
    print(f"before={before:.2f} disabled={disabled:.2f} enabled={after:.2f} ratio={after/before:.2%}")
    if disabled < min(speeds["A"]) or after < 0.97 * before:
        raise ValueError("Throughput acceptance threshold missed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("smoke", "performance"))
    p.add_argument("label")
    p.add_argument("--game", default="breakout")
    p.add_argument("--check-only", action="store_true", help="Check saved run results without starting a Runner")
    p.add_argument("--baseline", type=Path, default=BIN / "AnetRLRunner-rfd0201-d9ad2136.exe")
    args = p.parse_args()
    if not args.label.replace("_", "").isalnum():
        p.error("label must be letters, digits or underscores")
    HERE.mkdir(parents=True, exist_ok=True)
    if args.kind == "smoke":
        records = [run("atari", "AtariSmoke-01", 1, args.label, args.game, args.baseline.resolve(), args.check_only),
                   run("dropmerge", "DropMerge-01", 1, args.label, args.game, args.baseline.resolve(), args.check_only)]
    else:
        records = [run(case, "AtariSmoke-01", i, args.label, args.game, args.baseline.resolve(), args.check_only)
                   for i in range(1, 4) for case in "ABC"]
    if any(r["exit"] != 0 for r in records):
        raise SystemExit(1)
    if args.kind == "smoke":
        for workspace, record in zip(("AtariSmoke-01", "DropMerge-01"), records, strict=True):
            match_episodes(workspace, record["name"])
        for tag in ("11_count", "12_transitions", "15_replaced", "16_rank_lost"):
            if not records[0]["tags"].get(GROUP + tag):
                raise SystemExit("Missing smoke metric: " + tag)
    else:
        validate_performance(records)
