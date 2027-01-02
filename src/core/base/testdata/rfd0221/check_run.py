"""Run の実効設定・グラフ・記録・ログを RFD0221 §10 の受入13と照合する。"""
import argparse
import json
import math
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    problems = []
    # 学習・通常評価・greedy 評価に同じ報酬設定が届いたことを確かめる。
    for name, prefix in (("train", "AtariEnv"), ("eval", "run.eval.[eval].env"),
                         ("greedy", "run.eval.[greedy].env")):
        config = (run / "config" / f"env.{name}.txt").read_text(encoding="utf-8-sig").splitlines()
        for key, value in (("reward.mode", "raw"), ("reward.raw.life_loss", "-10")):
            if f"{prefix}.{key} = {value}" not in config:
                problems.append(f"{name}: expected {key} = {value}")

    # ゲーム記録の列と、短い Run でも値が出る 5 系列を集計する。
    counts = {f"{group}/32_life_loss_mean": 0 for group in ("42_env", "52_eval2", "53_evalg")}
    counts.update({f"{group}/33_life_loss_mean_ema": 0 for group in ("42_env", "52_eval2")})
    trace = False
    with (run / "metrics.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            record = json.loads(line)
            tag = record.get("tag")
            if tag == "metrics.trace.defs":
                trace |= "life_loss_count" in record["data"]["42_env/episode"]["keys"]
            if tag in counts and record.get("type") == "scalar":
                value = record.get("value", record.get("data"))
                if isinstance(value, (float, int)) and math.isfinite(value):
                    counts[tag] += 1
    if not trace:
        problems.append("42_env/episode: missing life_loss_count")
    for tag, count in counts.items():
        print(f"{tag}: {count} finite points")
        if not count:
            problems.append(f"{tag}: no finite points")

    # ログで評価と学習ゲームの完了、実行エラーと未読の報酬設定を確認する。
    sessions = set()
    train_game = False
    unread = False
    with (run / (run.name + ".log")).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if re.match(r"^\d\d:\d\d:\d\d", line):
                unread = "Unread config keys" in line
            if "[E]" in line or (unread and "reward" in line):
                problems.append(line.rstrip())
            match = re.search(r"run\.eval\.\[(eval|greedy)\]: session end\b", line)
            if match:
                sessions.add(match[1])
            game_end = "Game over." in line or "Game truncated by max_episode_frames." in line
            if "env.[train]" in line and game_end and " life_loss_count=" in line:
                train_game = True
    if sessions != {"eval", "greedy"} or not train_game:
        problems.append(f"completed evaluations: {sorted(sessions)}, train game: {train_game}")
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
