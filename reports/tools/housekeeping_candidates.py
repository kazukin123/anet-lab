"""利用側のルートで housekeeping の追加候補を判定する。"""

import argparse
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path, PureWindowsPath

FILE = Path("reports/housekeeping/candidates.json")
TIMEOUT = 60
SURFACES = {"claude": Path(".claude/skills"), "codex": Path(".agents/skills")}


def error(rule, expected, index=None, name=None, field=None, value=None):
    return dict(rule=rule, index=index, name=name, field=field, value=value, expected=expected)


def reject_constant(token):
    # json.loads が既定で許す NaN と Infinity を拒む。
    raise ValueError(token)


def nonempty(value):
    return isinstance(value, str) and bool(value)


def valid_check(value):
    # 引数の並びを確かめてから、実行ファイルにだけパスの制約を当てる。
    if not isinstance(value, list) or not value or not all(map(nonempty, value)):
        return False
    program = value[0]
    return not PureWindowsPath(program).anchor and not program.lower().endswith(
        (".py", ".bat", ".cmd", ".ps1", ".sh"))


FIELDS = {
    "name": ("[a-z][a-z0-9-]*", lambda v: nonempty(v) and re.fullmatch("[a-z][a-z0-9-]*", v)),
    "skill": ("nonempty skill name", nonempty),
    "check": ("nonempty strings starting with a command or relative executable", valid_check),
    "position": ("first or last", lambda v: v in ("first", "last")),
    "unit": ("nonempty unit", nonempty),
    "pct": ("number in (0, 100]", lambda v: type(v) in (int, Decimal) and 0 < v <= 100),
    "minutes": ("positive integer", lambda v: type(v) is int and v >= 1),
}


def field_errors(rows):
    # 値が欠けていても同じ行の他の誤りをすべて返す。
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            yield error(3, "object", index, value=row)
            continue
        name = row.get("name") if isinstance(row.get("name"), str) else None
        for field, (expected, valid) in FIELDS.items():
            if not valid(row.get(field)):
                yield error(3, expected, index, name, field, row.get(field))
        for field in row:
            if field not in FIELDS:
                yield error(3, "only " + ", ".join(FIELDS), index, name, field, row[field])


def has_skill(surface, skill):
    # 利用側でリンクした skill も対象にする。絶対パスや親への移動は許さない。
    path = PureWindowsPath(skill)
    return not path.anchor and ".." not in path.parts and (SURFACES[surface] / skill / "SKILL.md").is_file()


def reference_errors(rows, builtin):
    # 先に数えて、重複の最初の行にも印を付ける。
    counts = Counter(row["name"] for row in rows)
    for index, row in enumerate(rows, 1):
        name, skill = row["name"], row["skill"]
        if name in builtin or counts[name] > 1:
            yield error(4, "unique non-builtin name", index, name, "name", name)
        if not any(has_skill(surface, skill) for surface in SURFACES):
            yield error(4, "SKILL.md under .agents/skills or .claude/skills", index, name, "skill", skill)


def load_rows(builtin):
    # ファイル単位の誤りを先に切り分ける。ファイルが無い場合だけ追加なしとする。
    try:
        rows = json.loads(FILE.read_text(encoding="utf-8"), parse_float=Decimal, parse_constant=reject_constant)
    except FileNotFoundError:
        return [], []
    except (OSError, ValueError, RecursionError, InvalidOperation) as exc:
        return [], [error(2, f"Readable JSON array ({exc})")]
    if not isinstance(rows, list):
        return [], [error(2, "JSON array")]
    # 全行の欄が正しい場合に限り、名前の重複と skill の配置を検査する。
    return rows, list(field_errors(rows)) or list(reference_errors(rows, builtin))


def last_line(output):
    return next((line for line in reversed(output.splitlines()) if line.strip()), None)


def executable(program):
    # Windows の既定の探索では、親の実行ファイルの場所や作業フォルダも先に調べてしまう。
    if "/" in program or "\\" in program:
        return os.path.abspath(program)
    for folder in os.get_exec_path():
        candidate = shutil.which(os.path.join(os.path.abspath(folder), program))
        if candidate and not candidate.lower().endswith((".bat", ".cmd")):
            return candidate
    raise FileNotFoundError(program)


def evaluate(row, args):
    result = dict(row, result="option", exit_code=None, failure=None, reason_line=None, stderr_line=None)
    # 除外された行ではプロセスを起動しない。
    if (args.only and row["name"] not in args.only) or row["name"] in args.skip:
        return result
    if not has_skill(args.surface, row["skill"]):
        return dict(result, result="other_surface")

    # 子だけを UTF-8 モードで動かす。
    try:
        program, *arguments = row["check"]
        proc = subprocess.run([executable(program), *arguments], env={**os.environ, "PYTHONUTF8": "1"}, timeout=TIMEOUT,
                              capture_output=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return dict(result, result="failed", failure="timeout")
    except (OSError, ValueError):
        return dict(result, result="failed", failure="not_started")
    # 終了値1で標準エラーがあれば、対象なしと区別して報告に残す。
    result["exit_code"] = proc.returncode
    if proc.returncode == 0:
        return dict(result, result="selected", reason_line=last_line(proc.stdout))
    if proc.returncode == 1:
        if proc.stderr:
            return dict(result, result="stderr", stderr_line=last_line(proc.stderr))
        return dict(result, result="not_selected")
    return dict(result, result="failed", failure="exit")


def comma_list(value):
    return value.split(",")


def encode(value):
    # 標準の JSON エンコーダは Decimal を数値として出せない。指数を保ち、文字列の引用は標準に任せる。
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, list):
        return "[" + ",".join(map(encode, value)) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(k) + ":" + encode(v) for k, v in value.items()) + "}"
    return json.dumps(value, allow_nan=False)


def main():
    # 組み込みの名前は呼び出し側の表から受け取る。
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--surface", required=True, choices=SURFACES)
    parser.add_argument("--builtin", required=True, type=comma_list)
    parser.add_argument("--only", type=comma_list)
    parser.add_argument("--skip", type=comma_list, default=[])
    args = parser.parse_args()
    # 一つでも入力の誤りがあれば、先頭の行も含めて起動しない。
    rows, errors = load_rows(args.builtin)
    results = [] if errors else [evaluate(row, args) for row in rows]
    # 個別のコマンドの失敗は行に残し、道具の終了値とは分ける。
    print(encode(dict(ok=not errors, errors=errors, rows=results)))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
