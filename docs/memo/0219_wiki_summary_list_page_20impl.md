# wiki サマリ一覧と導線の実装メモ

## 概要

[RFD0219](0219_wiki_summary_list_page_10rfd.md) に従い、サマリから材料を探せる一覧と、サマリから一覧・目録へ戻る導線を生成する。[対象課題](../management/issues/issue-20261205-6727bc.md) の実装を行う。

## 主な変更

- `wiki_support.py` に引数なしの `summaries` を加える。`headers` の入力検査と各ページの値の計算を共有し、検査が全件通ったときに、固定の種類順とパス順で `docs/wiki/summary/README.md` を生成する。既存ファイルと同じバイト列なら書かない。
- `headers` がサマリの題の直後の生成区画を置き直す。`scan` は YAML ヘッダと導線を個別に検査し、その区画を長さから除く。一覧ファイルの除外はサマリの列挙で共有する。
- 目録とトップの README から一覧へリンクする。wiki の規約と設計文書 160 の日本語版を更新する。点検・ブランチ取り込み・材料取り込みのスキルとスキル一覧は Codex・Claude Code の両方を揃える。点検とブランチ取り込みだけで一覧を再生成する。
- リポジトリのサマリに `headers` を適用し、`summaries` で初回の一覧を生成する。

## テスト

公開の確認経路は `wiki_support.py` の CLI と生成された Markdown。隔離した Git 作業ツリーを使い、次の順で各挙動を RED から GREEN にする。

1. `summaries` が三種のサマリから一覧と JSON を生成する。空の種類、材料なし、空の更新日、空白付きのパス、表とコードのエスケープ、UTF-8 LF を確認する。
2. 再実行時は書き込まず更新時刻を保つ。既存ヘッダの値には依存せず、再生成した値を使う。
3. サマリ・概念の YAML の不備、目録・作業記録の欠落、引数の違反で停止する。失敗時の一覧と入力ページを確認する。
4. `headers` が深さごとの導線を修復し、後続の段落を保つ。再実行と既存の期待値を確認する。
5. `scan` が一覧をサマリから除き、導線と YAML の警告を個別に出す。長さの境界、概念ページ、下位の README と `eligible` を確認する。
6. レビュー対応では、各不具合を再現してから修正する。題末尾に改行がない場合の長さ、エスケープ済みの記号とコードの書式、リンク先のファイル名に URL の区切り文字を含む場合、不正な UTF-8、大小文字が混じるパスの順を確かめる。

## 検証

- `.venv/Scripts/python.exe -B src/core/base/testdata/rfd0202/wiki_test.py`
- `.venv/Scripts/python.exe -B src/core/base/testdata/rfd0095/wiki_test.py`
- `.venv/Scripts/python.exe -B src/core/base/testdata/rfd0114/issues_test.py`
- リポジトリでは `.venv/Scripts/python.exe -B reports/tools/wiki_support.py scan` の JSON を保存する。同じ Python で `reports/tools/wiki_support.py headers`、`reports/tools/wiki_support.py summaries`、`reports/tools/wiki_support.py scan` を続けて実行し、最後の JSON を別に保存する。警告の比較、表の行数と全リンクの行き先・アンカーの検査は RFD §9 の 7〜9 に従う。符号化されたファイル名は、アンカーからパスを分けてからデコードして調べる。もう一度 `headers` と `summaries` を実行し、`updated` が空で `written` が false になることも確認する。
- 受入 11 の固定文字列の件数を前後で比較する。更新したスキルと一覧の両方の写しを比較する。
- 表示は受入 10 に従う。Obsidian は実物の導線と手元の `.base` の条件を確認する。GitHub の表示は開発者が main へ反映したあとに確認する。

## 前提

- 実装前に開発者へ確認する設計判断は 0 件。RFD の確定事項と仕様に従う。RFD0203 と ADR 0097 は過去の判断として保持する。
- 既存のページ計算で確定した材料パスと表示名を YAML ヘッダと一覧生成で共有する。生成する導線の改行は題の行に合わせ、生成区画より後ろの本文をバイト単位で保つ。
- 行の順は、大文字と小文字を区別した `/` 区切りの相対パスの文字列でそろえる。題だけで終わるページでは、題と導線を区切るために加わる改行も長さから除く。
- 既存の Git 差分のうち、課題の派生一覧を作る際に同じファイルに現れる差分は、今回のレビュー対象を分かるようにする。
- GitHub での表示は push 後の受入。読み手が何を手がかりに探すか（U14）は実装後の調査。Obsidian の `.base` は手元の設定であり、条件を知らせる。

## 経過

- 2026-12-05 現行コードと既存テスト、関連の契約・ADR を照合。暫定指定が外れていることを確認した。

### 固定文字列の件数

| ファイル | 固定文字列（左から順） | 実装前 | 実装後 |
| --- | --- | --- | --- |
| `reports/tools/wiki_support.py` | `summaries`、`導線` | 10/0 | 19/4 |
| `src/core/base/testdata/rfd0202/wiki_test.py` | `summaries`、`導線` | 0/0 | 23/3 |
| `src/core/base/testdata/rfd0202/README.md` | `RFD0219` | 0 | 1 |
| `docs/wiki/README.md` | `summary/README.md`、`summaries`、`導線` | 0/1/2 | 4/4/8 |
| `docs/wiki/index.md` | `[サマリの一覧](summary/README.md)` | 0 | 1 |
| `README.md` | `(docs/wiki/summary/README.md)` | 0 | 1 |
| `docs/design/160_applications_and_tools.jp.md` | `summaries`、`導線` | 0/2 | 1/6 |
| `.agents/skills/anet-lint-wiki/SKILL.md` | `summaries` | 0 | 2 |
| `.agents/skills/anet-merge-branch/SKILL.md` | `summaries`、`導線` | 0/1 | 2/4 |
| `.agents/skills/anet-ingest-wiki/SKILL.md` | `導線` | 0 | 1 |
| `.agents/skills/README.md` | `サマリの一覧`、`導線` | 0/0 | 1/1 |
| `.claude/skills/anet-lint-wiki/SKILL.md` | `summaries` | 0 | 2 |
| `.claude/skills/anet-merge-branch/SKILL.md` | `summaries`、`導線` | 0/1 | 2/4 |
| `.claude/skills/anet-ingest-wiki/SKILL.md` | `導線` | 0 | 1 |
| `.claude/skills/README.md` | `サマリの一覧`、`導線` | 0/0 | 1/1 |

### 初回の検証結果

- repo の Python で `rfd0202/wiki_test.py` が 30 件、`rfd0095/wiki_test.py` が 23 件、`rfd0114/issues_test.py` が 34 件すべて成功。各コマンドは「検証」に記載。
- `.venv/Scripts/python.exe -B .scratch/rfd0219/verify_generation.py` で、`scan` → `headers` → `summaries` → `scan` を実行した。サマリ 447 本に導線が入り、一覧の行は 447 件。導線の警告は 447 件から 0 件。YAML ヘッダとサマリの長さの警告は前後とも 0 件。既存の出典リンク切れは前後とも 1 件。サマリの本文が保たれたことと、一覧の 903 リンク・サマリ導線の 1,341 リンクの行き先を確認した。再実行で `headers` と `summaries` の書き込みは 0 件。
- 検証の JSON は `.scratch/rfd0219/generation-check.json`、比較元は同じ場所の `scan-before.json` と `scan-after.json`。
- `git -c core.safecrlf=false diff --no-index --no-renames --name-status .agents/skills .claude/skills` は差分なし。上の表は固定文字列を大文字と小文字を区別して数え、すべて増加を確認した。
- 変更したコードは Python の補助 CLI とテスト。C++ のビルド対象に変更がないため Debug ビルドは省いた。

### レビューと修正

- 1 往復目は Codex・Claude とも実装計画は OK、実装は差し戻し。Codex が再現した導線付きの文字数、リンクの符号化、Markdown のエスケープ、不正な文字コードの診断を修正し、失敗時に入力ページを変えないこともテストした。
- Claude が見つけた OS による行順の差は、相対パスの文字列で並べて解消した。機械検査で当たった既存の用語は、RFD が転写を求める既存サマリの題名に含まれている。生成物の題名は原本にそろえた。並行して取り込まれた Montezuma の作業ノートのサマリでは、今回の変更に当たるのは導線と空行。
- 再検証は `rfd0202/wiki_test.py` 35 件、`rfd0095/wiki_test.py` 23 件、`rfd0114/issues_test.py` 34 件すべて成功。再生成では 447 行、一覧 903 リンク、導線 1,341 リンク。導線・YAML ヘッダ・長さの警告は前後とも 0 件。詳細は `.scratch/rfd0219/after-review-1/generation-check.json`。
- 2 往復目は Codex・Claude とも実装計画と実装は OK。原文は `.scratch/rfd0219/` の `review-20261205-2049-impl.md` と `review-20261205-2046-impl-claude.md`。Claude API の費用のログは、初回約 USD 2.47、再レビュー約 USD 4.13。

### 表示の確認

- GitHub での表示は main への反映後に受入 10 の (a)〜(e) を確かめる。課題は残件有りとする。
- Obsidian 1.15.1 で、RFD0203・ADR 0001・Montezuma の実験記録の各サマリから、一覧の該当見出しと目録へ移動できることを確かめた。検証用の Base で Summary と同じフォルダ条件に `page_kind == "サマリ"` を加えると、448 件が 447 件になり一覧の行が外れた。
- 読み手が何を手がかりに探すか（U14）は利用後に確かめる。

## 完了報告

- サマリ一覧と戻る導線を生成し、点検とブランチ取り込みで再生成する手順をそろえた。実装と Obsidian の確認は完了。
- GitHub の表示を確かめるまで、課題の判定は残件有り。新規の起票候補はなし。
