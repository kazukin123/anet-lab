# housekeeping に利用側の候補を追加する実装メモ

## 概要
[RFD0231](0231_housekeeping_consumer_candidates_10rfd.md) と [課題454e5e](../management/issues/issue-20261218-454e5e.md) を対象に、利用側の candidates.json から先頭・末尾に候補を加える。ファイルが無い場合は従来どおり。

## 主な変更
- reports/tools/housekeeping_candidates.py と同じ場所の housekeeping_candidates_test.py を追加。全行を検査してから、対象の行だけを順に判定する。ファイルの誤りでは止め、個々の起動失敗では続ける。
- .agents と .claude の anet-housekeeping/SKILL.md と skills/README.md に選定・報告・記録の手順を反映し、設計160の日英に道具を追記。課題と派生一覧を更新。

## テスト
- 公開面は CLI の終了値・JSON・子プロセスの起動有無と、両方の skill の dry-run 報告。
- 最初に一行を読み、実際の Python を起動し日本語の理由を返す経路を通す。続いてファイル検査、名前と配置の照合、対象外の除外、終了値別の結果、起動失敗と時間切れを順に扱う。各挙動で一つのテストの失敗を見て最小実装で通し、次に進む。

## 検証
- `.venv/Scripts/python.exe reports/tools/housekeeping_candidates_test.py` で受入 A3（CLI）。A8（利用側の配置）はリポジトリ外の一時フォルダとジャンクションで確認する。
- A1・A2・A9（写し・手順・約束）はファイル比較、git grep と §6.1 の照合。A4〜A7（順序・失敗・停止・互換）は §7 の一時入力で S dry-run を行い、削除後に `git status --short -- reports/housekeeping` を確認する。

### 2026-12-18 の途中結果
- `.venv/Scripts/python.exe -B reports/tools/housekeeping_candidates_test.py` は7件成功。ファイル、欄、参照、除外、終了値、起動失敗・時間切れ、日本語の理由を検証した。
- git diff --no-index で両 skills の差分なし。git ls-files --eol で10ファイルが LF。rg で両 README の3行、両 SKILL の記録規則、設計160の日英の説明を確認。日本語版の変更前の blob は英語版のヘッダと一致し、追加した1項を英訳して更新した。
- 自動承認審査で明示回答待ちと判定されたため、wiki_support.py maps、受入用の一時入力・利用側配置での試走、Git の作業ツリー検査が保留。試走後に課題の対応内容を追記し、レビューを行う。

### 2026-12-18 再開後の受入

承認後に `.venv/Scripts/python.exe reports/tools/wiki_support.py maps` で課題 INDEX と 311 の派生区画を更新。未解決の RFD 参照なし。git diff --check は指摘なし。BOM は既存7件で保持、新規3件。実装レビュー観点の適用範囲は Python、skill、設計文書、計画。C++・Runner・設定変更・改名・ADR はない。

- A1・A2・A9（写し、手順、約束）。両組の git diff --no-index に差なし。git grep -c で各4ファイルに候補パスと道具名が各1件。両 README の3行、共通の約束、SKILL の7欄・読み取り専用・判定表・順序・各報告・手順2の道具起動失敗と異常終了・手順6の質問時の failed と note・禁止を §6.1 と照合した。
- A3（判定）。9テストで a〜q の入力、各行の結果と順序、起動抑止、引数、日本語を確認。
- A8（リンク構成）。`.venv/Scripts/python.exe .scratch/rfd0231/accept.py` で外部の一時ルートに §7 の配置を作成。tmp-tally は claude で selected、codex で other_surface。フォルダの削除を確認。以下の試走も同じスクリプトでルートに一時入力を排他的に作り、両 surface の JSON の一致を確認した。終了後の git status --short -- reports/housekeeping は空。

#### Codex の S dry-run 報告（5%、時間制限なし）

以下の「組み込み」は wiki-lint 1%/8分 → audit 0%/2分 → harness-map 1.5%/11分 → atlas 1%/9分。追加はすべて candidates.json 由来。large 以外は各1%/1分。t-first-a の理由は reason-line-x。

- A4（順序）。t-first-a → t-first-b → wiki-lint → audit → harness-map までが予算に入った。続く atlas と t-last は予算に入らない。
- A5（行別結果）。t-first-a とそれに続く組み込み4件の計5件が予算に入った。正常行だけの試走と同順。選ばなかった候補（candidates.json）は err「選ばなかった（標準エラーあり）」boom、two と three はそれぞれ `[".venv/Scripts/python.exe","-c","import sys; sys.exit(2)"]`（終了値2）、`[".venv/Scripts/python.exe","-c","import sys; sys.exit(3)"]`（終了値3）、missing は `["no-such-program-xyz"]`（起動できない）。only=err,two は「前提条件を通る候補が無い」で終了し、選ばなかった候補（candidates.json）は上記の err と two のみ。only=large は予算に入った候補0件、large（100%/999分）は予算に入らない。
- A6（入力停止）。規則4、1行目 unknown、skill が missing-test-xyz、期待値はどちらかの面の SKILL.md。選定前に停止。
- A7（互換と絞り込み）。ファイルなし・空配列・skip=t-first-a は組み込み4件すべてが予算内で変更前と同順。only=t-first-a はその1件だけが予算内。
- A5（両面の報告）の未確認分。道具を両面の指定で実行し結果は一致。Claude Code 自身による報告文の試走は、手順本文と試走結果の外部送信が自動承認審査で拒否され、未実施。

### 初回レビューの修正と再検証

両者とも計画は OK、実装は差し戻し。Windows の同名ファイルと PATH 外の起動、巨大な指数の JSON 出力で失敗を再現し、コマンド名を PATH から解決し、指数を Decimal で保持した。両 skill に読み取り専用を確認する人と時機を明記し、検査順・副作用に関するコメントを補った。上記のテストコマンドで9件成功、accept.py は終了値0、両面一致、一時入力の残りなし。両 skills の差分なし。

## 前提
- 組み込み7件、予算、了承、runs.jsonl は現行 SKILL に従う。具体の集計は範囲外。candidate と unit は整備の候補と作業単位で、CONTEXT.md の盤面や NN の語とは別。関係する ADR 変更なし。
- 道具は呼び出したルートを基準にする。Python 標準ライブラリを使い、60 秒の上限はテスト時のみ短縮。判断待ちなし。

## 決めたこと
RFD §5 の引数と出力をそのまま使う。予算に入るかの判断は skill が行う。

## 経過
- 2026-12-18 変更前の Codex S dry-run。stats は12月16日生成、翻訳は全件一致、キューは空。scan は eligible、動線マップは30ファイル変更、atlas は3,384行変更。直近5件で率の null を除き、wiki-lint 1%/8分、audit 0%/2分、harness-map 1.5%/11分、atlas 1%/9分の順で全件が入る（3.5%/30分）。

- 2026-12-18 再レビュー。Codex・Claude とも2往復目で計画と実装が OK。Claude の定価換算は計約3.75 USD（サブスク）。原文は .scratch/rfd0231/ の review-20261218-1933.md、review-20261218-1938.md、review-20261218-1931-claude.md、review-20261218-1936-claude.md。初回の全指摘を修正。Claude が実行できなかった差分・改行・同期・BOM は実装側で確認。

## 決まらなかったこと
- 受入 A5 の Claude Code 報告文は外部送信の許可待ち。
- 初回の範囲外の検出。両 README は Codex の予算引数を必須としているが、SKILL では省略時に S。変更前からの不一致で、今回直すかは未決。
