# ユーザー単位の hook のひな型

`~/.claude/`（ユーザー単位の設定）に置いて使う Claude Code の hook の控えである。**実際に動くのは `~/.claude/` のほうで、このフォルダのファイルはどこからも読まれない。** 新しい PC に入れるときのひな型と、中身の参考に使う。

リポジトリ単位の hook はここに置かない。正本は [.agents/hooks/](../hooks/) で、[.claude/settings.json](../../.claude/settings.json) と [.codex/hooks.json](../../.codex/hooks.json) から呼ぶ。

## 一覧

| ファイル | 置き先 | 中身 |
| --- | --- | --- |
| [session_title_cue.py](session_title_cue.py) | `~/.claude/hooks/session_title_cue.py` | `anet-` で始まるスキルが起動したら、セッション名を付け直す合図を Claude に渡す。開発者が自分で付けた名前は、Claude に変えさせない |
| [settings.example.json](settings.example.json) | `~/.claude/settings.json` の `hooks` に書き足す | 上のスクリプトを呼ぶ設定 |

ユーザー単位に置くのは、セッション名の付け方が個人の好みで、スクリプトが Claude のデスクトップアプリの文書化されていない内部の記録を読むためである。

ユーザー単位なので、すべてのリポジトリで動く。合図は `anet-` のスキルにしか出ないが、自分で付けた名前を変えさせない働きは、どのリポジトリにも及ぶ。

## 新しい PC に入れるとき

1. `session_title_cue.py` を `~/.claude/hooks/` に写す。設定より先に置く。スクリプトが無いまま設定だけがあると、Python が終了コード 2 を返し、Claude Code が発言の送信を止める。
2. `settings.example.json` の `hooks` を `~/.claude/settings.json` に書き足す。`<ユーザー名>` は、その PC のものに直す。ファイルごと上書きしない（ほかの設定が消える）。

## 直すとき

`~/.claude/` のほうを直したら、このフォルダにも写す。自動では同期しない。
