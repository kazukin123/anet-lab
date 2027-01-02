"""Claude Code hook: anet のスキルが起動したら、セッション名を付け直す合図を Claude に渡す。

UserPromptSubmit（/anet-xxx を打ったとき）と PostToolUse の Skill（Claude がスキルを呼んだとき）で動く。
名前はここでは付けない。付けるのは合図を読んだ Claude で、デスクトップアプリの set_session_title を使う。
開発者が自分で付けた名前のセッションでは合図を出さない。

PreToolUse の set_session_title でも動き、開発者が自分で付けた名前のセッションを Claude が改名しようとしたら止める。
アプリの改名の承認を断ると応答全体が止まるが、hook で止めれば Claude は理由を受け取って応答を続けられる。
"""
import glob
import json
import os
import re
import sys

# 作業の終わりや途中で使うスキル。セッションの主題を表さないので合図を出さない。
SKIP_SKILLS = {
    "anet-prepare-commit",
    "anet-improve",
    "anet-create-issue",
    "anet-update-issue",
}

SLASH_RE = re.compile(r"^\s*/(anet-[\w-]+)(?:\s+(.*))?", re.S)
COMMAND_NAME_RE = re.compile(r"<command-name>/?(anet-[\w-]+)</command-name>")
COMMAND_ARGS_RE = re.compile(r"<command-args>(.*?)</command-args>", re.S)
MAX_ARGS_CHARS = 200


def skill_from_prompt(prompt):
    m = COMMAND_NAME_RE.search(prompt)
    if m:
        a = COMMAND_ARGS_RE.search(prompt)
        return m.group(1), a.group(1) if a else ""
    m = SLASH_RE.match(prompt)
    if m:
        return m.group(1), m.group(2) or ""
    return None, ""


def skill_from_tool(tool_input):
    skill = str(tool_input.get("skill", "")).split(":")[-1]
    if not skill.startswith("anet-"):
        return None, ""
    return skill, str(tool_input.get("args", "") or "")


def desktop_title_source(session_id):
    """デスクトップアプリの記録から、今の名前の付け方を返す。

    値は user（開発者が付けた）・auto（アプリが付けた）・tool（Claude が改名ツールで付けた）。
    記録はアプリ内部のファイルで文書化されていないので、見つからなければ None を返す。
    hook の入力の session_title は、デスクトップでは自動の名前でも入るので見分けに使えない。
    """
    appdata = os.environ.get("APPDATA")
    if not appdata or not session_id:
        return None
    needle = f'"cliSessionId":"{session_id}"'.encode("utf-8")
    pattern = os.path.join(appdata, "Claude", "claude-code-sessions", "*", "*", "local_*.json")
    for path in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        with open(path, "rb") as f:
            raw = f.read()
        if needle in raw:
            return json.loads(raw.decode("utf-8")).get("titleSource")
    return None


def cue_text(skill, args):
    args = " ".join(args.split())[:MAX_ARGS_CHARS]
    head = f"[セッション名の合図] スキル /{skill} が起動した"
    head += f"（引数: {args}）。" if args else "。"
    return "\n".join([
        head,
        "このセッションの名前を、主題と工程が分かる短い日本語に付け直す"
        "（例: PRD121 グリル、PRD128 実装、PRD129 レビュー、課題の棚卸し）。",
        "使うのは mcp__ccd_session_mgmt__set_session_title（session_id は \"self\"）。"
        "deferred なら ToolSearch で読み込む。",
        "このセッションで先に別の主題を扱っていたなら、主題が変わったときだけ付け直す。"
        "同じ主題の続き（グリルのあとのレビューなど）なら変えない。",
        "改名のツールが無い環境では何もしない。",
    ])


RENAME_DENY_REASON = (
    "このセッションの名前は開発者が自分で付けたので、改名しない。"
    "開発者がこのセッションの改名を頼んでいたなら、新しい名前の案を本文で示し、"
    "タイトルバーから変えてもらう。応答はそのまま続ける。"
)


def emit(event, **fields):
    out = {"hookSpecificOutput": {"hookEventName": event, **fields}}
    sys.stdout.write(json.dumps(out, ensure_ascii=True))


def guard_rename(data):
    tool_input = data.get("tool_input") or {}
    if tool_input.get("session_id") != "self":
        return  # 他のセッションの改名は開発者が頼んだときに限られるので止めない
    if desktop_title_source(str(data.get("session_id", ""))) != "user":
        return
    emit("PreToolUse", permissionDecision="deny", permissionDecisionReason=RENAME_DENY_REASON)


def main():
    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if data.get("agent_id"):
        return  # サブエージェントは自分が動くセッションを改名できない
    event = data.get("hook_event_name", "")
    if event == "PreToolUse":
        guard_rename(data)
        return
    if event == "UserPromptSubmit":
        skill, args = skill_from_prompt(str(data.get("prompt", "")))
    elif event == "PostToolUse":
        skill, args = skill_from_tool(data.get("tool_input") or {})
    else:
        return
    if not skill or skill in SKIP_SKILLS:
        return
    if desktop_title_source(str(data.get("session_id", ""))) == "user":
        return  # 開発者が自分で付けた名前は変えない（改名の承認も求めない）
    emit(event, additionalContext=cue_text(skill, args))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass  # 合図や改名の止めが効かないだけにして、プロンプトや道具の呼び出しは止めない
