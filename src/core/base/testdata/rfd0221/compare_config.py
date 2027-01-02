from pathlib import Path
import argparse
import json
import re

ENVS = ("Atari", "DropMerge", "GridMaze", "GridMaze_muzero", "LunarLander", "ImageCls", "CartPole")
GROUPS = ("42_env", "51_eval1", "52_eval2", "53_evalg", "54_evalgs")
ROOT = Path(__file__).resolve().parents[5]


def expected(before, env, specification):
    pairs = re.findall(r"^\| `(\w+Env)\.(\w+)` \| `\1\.(reward\.\w+)` \|$",
                       specification, re.MULTILINE)
    if len(pairs) != 8:
        raise ValueError("expected eight renamed settings in RFD0221 section 7.2")
    renames = {old: new for _, old, new in pairs}
    # 元の全キー・値を保持し、RFD が列挙した差だけを許す。
    result = {}
    for key, value in before.items():
        prefix, _, name = key.rpartition(".")
        result[prefix + "." + renames[name] if name in renames else key] = value
    if env != "Atari":
        return result
    old_mode = re.search(r"\(b\) `(AtariEnv\.\w+)`（`true`）", specification)
    if old_mode is None or result.pop(old_mode[1]) != "true":
        raise ValueError("unexpected Atari reward baseline in RFD0221 acceptance 11")
    if result.pop("app.eval_trace_panel.columns.[320]") != "$env_step since_reward_steps":
        raise ValueError("unexpected baseline for Atari Evaluation Trace column 320")
    result.update({
        "AtariEnv.reward.mode": "clip",
        "AtariEnv.reward.raw.life_loss": "0",
        "AtariEnv.reward.clip.life_loss": "0",
    })
    tags = re.findall(r"^M1\.\[(\S+_life_loss_mean(?:_ema)?)\]\s*=\s*(.+)$",
                      specification, re.MULTILINE)
    if len(tags) != 8:
        raise ValueError("expected eight scalar definitions in RFD0221 section 7.5")
    for tag, value in tags:
        for scope in ("M1", "metrics.scalar"):
            result[f"{scope}.[{tag}]"] = value.strip()
    for group in GROUPS:
        key = f"metrics.trace.[{group}/episode]"
        tokens = result[key].split()
        if tokens.count("since_reward_steps") != 1:
            raise ValueError(f"expected one since_reward_steps in {key}")
        result[key] = result[key].replace("since_reward_steps", "since_reward_steps life_loss_count")
    return result


def load_snapshot(directory, env):
    path = directory / (env + ".json")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not data or not all(isinstance(value, str) for value in data.values()):
        raise ValueError(f"{path}: expected a nonempty object with string values")
    return data


def main():
    parser = argparse.ArgumentParser(description="RFD0221 の 7 環境の設定採取結果を比較する")
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    rfd = ROOT / "docs/memo/0221_atari_life_loss_penalty_10rfd.md"
    specification = rfd.read_text(encoding="utf-8-sig")
    failed = False
    for env in ENVS:
        try:
            old = load_snapshot(args.before, env)
            actual = load_snapshot(args.after, env)
            wanted = expected(old, env, specification)
        except (OSError, ValueError, KeyError) as error:
            print(f"{env}: {error}")
            failed = True
            continue
        # 新しいグラフの式は空白の数を問わず、それ以外は文字列値まで照合する。
        for key in wanted.keys() & actual.keys():
            if key.endswith(("_life_loss_mean]", "_life_loss_mean_ema]")):
                wanted[key] = " ".join(wanted[key].split())
                actual[key] = " ".join(actual[key].split())
        delta = [key for key in sorted(wanted.keys() | actual.keys()) if wanted.get(key) != actual.get(key)]
        print(f"{env}: {len(delta)} unexpected differences")
        for key in delta:
            print(f"  {key}: expected {wanted.get(key)!r}, actual {actual.get(key)!r}")
        failed |= bool(delta)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
