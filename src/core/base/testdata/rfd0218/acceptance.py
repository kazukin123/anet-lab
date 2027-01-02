import argparse
import ctypes
import json
import re
import shlex
import subprocess
import time
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
RUNNER_DIR = ROOT / "apps/runner"
WORKSPACE = ROOT / "data/workspaces/AtariRnd-02"
EXP_LIMIT = 4_000_000
CAP_PAUSE_MESSAGE = b"Training paused automatically"
CLOSE_MESSAGE = b"RunnerFrame::OnClose() called."
PREFIX = "38_agent_top_episode/"
LENGTH_TAGS = ("17_length_min", "18_length_mean", "19_length_max")
COUNTER_TAGS = ("20_length_lost", "25_expired_replaced", "26_expired_count")
COUNT_TAG = "11_count"
TIE_PATH = "DefaultDQNAgent.learner.top_episode.tie."
END_LINE = re.compile(
    r"env\.\[train\]\.\[(\d+)\]: (Game over\.|Game truncated by max_episode_frames\.)"
    r".*? game_(?:len|steps)=(\d+).*? episode_count=(\d+)"
)
ADMISSION_LINE = re.compile(
    r"Top episode (admitted|replaced): source_lane=(\d+) episode_count=(\d+)"
    r".*? episode_length=(\d+)"
)


def stage_arguments(seed, run_name):
    lines = (ROOT / "apps/11_batch_run.bat").read_text(encoding="cp932").splitlines()
    variables = {}

    def expand(value):
        return re.sub(r"%([A-Z0-9_]+)%", lambda match: variables.get(match[1], match[0]), value)

    # ステージ 118 に届くまでの定義を使い、その行で渡した引数だけを変換する。
    for line in lines:
        definition = re.fullmatch(r'SET "([A-Z0-9_]+)=(.*)"', line)
        if definition:
            variables[definition[1]] = expand(definition[2])
        if "call :run_exe" in line and "app.run_name=run_{t}_118_mz_r1k_sail_memlbtd_s1" in line:
            arguments = expand(line.split("call :run_exe ", 1)[1])
            if re.search(r"%[A-Z0-9_]+%", arguments):
                raise ValueError(f"Unresolved stage arguments: {arguments}")
            overrides = {
                "run.seed": str(seed),
                "app.batchrun.exp_exit_step": "-1",
                "app.run_name": run_name,
            }
            result = []
            for argument in shlex.split(arguments):
                key, separator, value = argument.partition("=")
                result.append(key + separator + overrides.get(key, value))
            # 元の引数が変わったまま別条件で走らないよう、置き換えの対象を確認する。
            for key in overrides:
                if not any(argument.startswith(key + "=") for argument in result):
                    raise ValueError(f"Stage 118 has no {key}")
            return result + [
                TIE_PATH + "mode=fresh_shorter",
                TIE_PATH + "fresh_shorter.lifetime_steps=2000000",
                "app.train_pause_step=-1",
                f"app.exp_pause_step={EXP_LIMIT}",
            ]
    raise ValueError("Stage 118 was not found in apps/11_batch_run.bat")


def close_runner(pid, run_name):
    # このプロセスのメインウィンドウだけを閉じ、Runner に通常の保存と終了処理を任せる。
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    closed = []

    @callback_type
    def visit(window, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == pid:
            title = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(window, title, len(title))
            if title.value == f"{run_name} - ANET RL Runner":
                closed.append(bool(user32.PostMessageW(window, 0x0010, 0, 0)))
                return False
        return True

    user32.EnumWindows(visit, 0)
    return any(closed)


def read_complete_lines(handle):
    # 書きかけの行は次回に読み直せるようにし、途中までの JSON やログを判定に使わない。
    while True:
        start = handle.tell()
        line = handle.readline()
        if not line.endswith(b"\n"):
            handle.seek(start)
            return
        yield line


def metric_records(path):
    # 定義の JSON や書きかけの行を飛ばし、上位エピソードの測定値だけを返す。
    with path.open("rb") as handle:
        for line in handle:
            if b'"tag":"' + PREFIX.encode() not in line or not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if {"type", "tag", "step", "value"} <= row.keys() and row["tag"].startswith(PREFIX):
                yield row["tag"][len(PREFIX):], row["step"], row["value"]


def verify_run(directory, run_name):
    # 受入 10 の実効設定を先に確認し、設定違いの Run を照合に使わない。
    agent = (directory / "config/DefaultDQNAgent.txt").read_text(encoding="utf-8-sig")
    env = (directory / "config/env.train.txt").read_text(encoding="utf-8-sig")
    for key, value in (
        ("mode", "fresh_shorter"),
        ("fresh_shorter.lifetime_steps", "2000000"),
    ):
        assert re.search(rf"(?m)^{re.escape(TIE_PATH + key)}\s*=\s*{value}\s*$", agent.replace(",", "")), key
    assert re.search(r"(?m)^(?:AtariEnv\.)?episodic_life\s*=\s*false\s*$", env)

    # 受入 6 は、最初に保持本数が正になった step の長さと、3 つの累積・期限指標を読む。
    metric_steps = {tag: set() for tag in LENGTH_TAGS + COUNTER_TAGS}
    positive_count = None
    for tag, step, value in metric_records(directory / "metrics.jsonl"):
        if tag == COUNT_TAG and value >= 1 and positive_count is None:
            positive_count = step
        if tag in metric_steps:
            metric_steps[tag].add(step)
    for tag in COUNTER_TAGS:
        assert metric_steps[tag], tag
    log_path = directory / f"{run_name}.log"
    paused_at_cap = False
    closed = False
    with log_path.open("rb") as handle:
        for line in handle:
            paused_at_cap |= CAP_PAUSE_MESSAGE in line
            closed |= CLOSE_MESSAGE in line
    if not closed:
        raise ValueError(f"Runner shutdown was not recorded: {log_path}")
    if positive_count is not None and positive_count > EXP_LIMIT:
        raise ValueError(f"First positive memory count exceeds {EXP_LIMIT}: step={positive_count}")

    # 受入 10 の上限に達して記憶が空のときにだけ、長さと採用ログを未確認として返す。
    if positive_count is None:
        config = (directory / "config/config_data.txt").read_text(encoding="utf-8-sig").replace(",", "")
        if not paused_at_cap or not re.search(rf"(?m)^app\.exp_pause_step\s*=\s*{EXP_LIMIT}\s*$", config):
            raise ValueError(f"Run ended before its {EXP_LIMIT} exp step cap with no positive memory count.")
        if not re.search(r"(?m)^app\.train_pause_step\s*=\s*-1\s*$", config):
            raise ValueError("Run has another automatic pause configured.")
        print(f"No positive memory count through {EXP_LIMIT} exp steps.", flush=True)
        return False
    for tag in LENGTH_TAGS:
        assert positive_count in metric_steps[tag], (tag, positive_count)

    # 受入 10 の採用・入れ替えの全行を、同じ lane・エピソード番号の学習終了行と照合する。
    ends = {}
    admissions = []
    with log_path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if match := END_LINE.search(line):
                lane, cause, length, episode = match.groups()
                ends[(lane, episode)] = (int(length), cause)
            if "Top episode admitted" in line or "Top episode replaced" in line:
                match = ADMISSION_LINE.search(line)
                assert match, line
                kind, lane, episode, length = match.groups()
                admissions.append((kind, lane, episode, int(length)))
    assert admissions, "Positive memory count without an admission log"
    truncated = 0
    for kind, lane, episode, length in admissions:
        observed = ends.get((lane, episode))
        assert observed and length == observed[0], (kind, lane, episode, length, observed)
        truncated += observed[1].startswith("Game truncated")
    print(f"All six metrics present. Length metrics and first positive count share exp step {positive_count}.")
    print(f"Matched {len(admissions)} admission/replacement logs to training ends ({truncated} truncations).")
    return True


def run(seed):
    # 今回の Run のログとウィンドウを識別できる名前で起動する。
    start_time = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d-%H%M%S")
    run_name = f"tmp_{start_time}_rfd0218_s{seed}"
    directory = WORKSPACE / "runs" / run_name
    arguments = stage_arguments(seed, run_name)
    print(json.dumps({"run": str(directory), "arguments": arguments}, ensure_ascii=False), flush=True)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    startup_log = ROOT / ".scratch" / f"{run_name}-startup.log"
    startup_log.parent.mkdir(exist_ok=True)
    with startup_log.open("wb") as output:
        process = subprocess.Popen(
            [RUNNER_DIR / "bin/Release/AnetRLRunner.exe", "--workspace", str(WORKSPACE), *arguments],
            cwd=RUNNER_DIR, stdout=output, stderr=subprocess.STDOUT, startupinfo=startup,
        )
        metric_file = directory / "metrics.jsonl"
        log_file = directory / f"{run_name}.log"
        while not metric_file.is_file() and process.poll() is None:
            time.sleep(1)
        if metric_file.is_file():
            with metric_file.open("rb") as handle:
                count_marker = ('"tag":"' + PREFIX + COUNT_TAG + '"').encode()
                log_offset = 0
                positive_step = None
                paused_at_cap = False
                while process.poll() is None:
                    # 同じ学習更新の長さ指標を残せるよう、ログの採用通知よりメトリクスを先に見る。
                    if positive_step is None:
                        for line in read_complete_lines(handle):
                            if count_marker in line and (row := json.loads(line)).get("value", 0) >= 1:
                                positive_step = row["step"]
                                break
                    # 上限では自動 pause を使い、上限に達した証拠をログに残す。
                    if positive_step is None and not paused_at_cap and log_file.is_file():
                        with log_file.open("rb") as log:
                            log.seek(log_offset)
                            paused_at_cap = any(CAP_PAUSE_MESSAGE in line for line in read_complete_lines(log))
                            log_offset = log.tell()
                    if positive_step is not None or paused_at_cap:
                        step = positive_step if positive_step is not None else EXP_LIMIT
                        if close_runner(process.pid, run_name):
                            print(f"Requested graceful shutdown at exp step {step}.", flush=True)
                            break
                    time.sleep(1)
            status = process.wait()
        else:
            status = process.wait()
    if status != 0:
        raise RuntimeError(f"Runner exited with status {status}. See {directory}.")
    return verify_run(directory, run_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show-arguments", action="store_true")
    mode.add_argument("--verify-run", type=Path)
    options = parser.parse_args()
    if options.show_arguments:
        print(json.dumps(stage_arguments(1, "tmp_rfd0218"), indent=2))
    elif options.verify_run:
        if not verify_run(options.verify_run, options.verify_run.name):
            raise SystemExit(2)
    elif not run(1) and not run(2):
        raise SystemExit(2)
