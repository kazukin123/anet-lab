# スキル一覧

この README は `.agents/skills/`(Codex が読む)と `.claude/skills/`(Claude Code が読む)の両方に同じ内容で置く。2 つのディレクトリは実体コピーで、ジャンクションではない。SKILL.md やこの表を直したら両方へ反映し、`diff -rq .agents/skills .claude/skills` で差が無いことを確認する。

起動は Codex が `$name`、Claude Code が `/name`。引数はその後ろに空白区切りで続ける。

## プロジェクト固有

このリポジトリのために書いたもの。`anet-` 接頭辞は、定常整備系に限らない(`anet-review` など)。Codex 向けの表示名は各 `agents/openai.yaml` にある。

| スキル | 用途 | 起動例 | 主な出力先 |
|---|---|---|---|
| anet-housekeeping | 残トークンと残時間の予算内で、下の定常整備と利用側の `reports/housekeeping/candidates.json` の行を自動選定して順に回す。予算は `auto` / `S` / `M` / `L` / `NN%`。Codex は残量 API が無いので予算引数が必須 | `/anet-housekeeping S dry-run`、`$anet-housekeeping M` | `reports/housekeeping/runs.jsonl` |
| anet-stats | git 履歴とローカル Run フォルダから定点統計を再生成し、digest を追記する。分類の正本は `reports/tools/categories.json` | `/anet-stats` | `reports/stats/` |
| anet-ingest-wiki | 正本のサマリを作り、概念のページへ主張と横断的知見を取り込む。トピック別まとめの新設時は課題区画も生成する | `$anet-ingest-wiki` | `docs/wiki/`、INDEX |
| anet-lint-wiki | サマリの鮮度・撤回・リンク・実装済み RFD と見立てを点検し、サマリの一覧などの派生一覧を再生成する | `$anet-lint-wiki` | `docs/wiki/`、INDEX |
| anet-query-wiki | anet の問いを wiki と正本で調べ、見立てや調べた答えを同じ応答で記録する | `$anet-query-wiki`、`/anet-query-wiki` | 該当する正本、`docs/wiki/` |
| anet-audit | 観点 1 つ×範囲 1 つで定点監査し、指摘を issue へ記録する。既存課題は AI の判定を更新し、本文へは追記だけを行う（足す節は anet-create-issue の「起票のあとの追記」） | `$anet-audit lens=refactor scope=318_rl_core` | `docs/management/issues/`、INDEX、wiki の課題区画 |
| anet-translate-docs | `docs/design/*.jp.md` を 1 本ずつ英訳して `.en.md` を隣に置く。訳元の blob hash を 1 行目に持つ | `/anet-translate-docs 010_framework_overview.jp.md` | `docs/design/*.en.md`、`reports/translate/glossary.json` |
| anet-survey-queue | `reports/INDEX.md` のキューからサーベイを 1 件回し、済みへ移す。`survey` か `paper-details` スキルが必要 | `/anet-survey-queue` | `reports/survey/*.md`、`reports/paper/*.md`、`reports/INDEX.md` |
| anet-archify-atlas | Archify スキルで 5 図の architecture atlas を生成する。明示起動のみ | `$anet-archify-atlas` | `docs/archify/` |
| anet-harness-map | AI ハーネス(指示・規約・設計文書・skill・memory・CI)の動線マップを再生成する。公開版は `docs/agents/`(README + Archify 2 図)、個人版は `.scratch/harness-map/`。Archify スキルが必要。明示起動と anet-housekeeping の変更検知から | `$anet-harness-map` | `docs/agents/`、`.scratch/harness-map/` |
| anet-prepare-commit | 会話と Git 差分からコミット文案と対象ファイル一覧を整理する。作業の終わりに「対象を整理してステージする」が選ばれたら、そのまま対象をステージする。明示起動などでは、整理してからステージするかを聞く。コミットが対応した課題に AI が済んだと判定したものがあれば、先に解決にするかを聞き、選ばれた課題を解決にする。選ばれたときだけ `git add` と部分 stage（`git apply --cached` と `reports/tools/stage_issue_memos.py --stage`）。commit も push もしない | `/anet-prepare-commit`、`$anet-prepare-commit`、作業の終わりの提案で「対象を整理する」か「対象を整理してステージする」を選ぶ | 報告。選ばれたときは `docs/management/issues/`、INDEX、wiki の課題区画、Git index |
| anet-prepare-commit-stage | anet-prepare-commit を「対象を整理してステージする」が選ばれたものとして進める入口。ステージするかを聞かずに、整理した対象をステージする。解決の候補の確認は省かない。commit も push もしない。明示起動のみ | `/anet-prepare-commit-stage`、`$anet-prepare-commit-stage` | anet-prepare-commit と同じ |
| anet-create-rfd | 題材または既存 RFD から、根拠を調べた質疑、起草、任意の別モデル検討（Claude Code だけ）、自己点検、レビューと差し戻し対応まで進め、未決を示して停止する。実装へ進まない。グリルの冒頭で質問予定数と質問内容の箇条書きを示す。既存 RFD では要点も示す。グリルの規律は mattpocock/skills の grill-with-docs から派生。明示起動と、言葉で起票・暫定の起票・改訂・グリルを頼まれたときだけ始める。RFD が要りそうなだけでは始めず、課題と暫定 RFD の起票を提案して了承を待つ | `/anet-create-rfd 0091_checkpoint_load_optimizer_options_10rfd.md`、言葉で「暫定 RFD を起こして」などと頼む | `docs/memo/*_10rfd.md`、`docs/management/issues/`、`CONTEXT.md`、`docs/adr/`、`docs/wiki/` |
| anet-summary-page | 会話の案・判断・進捗・残件をスマホで見返せる非公開ページにまとめ、会話の進みに合わせて更新する。グリル・実験などの開始条件、作成の依頼、引き継ぎで使う | `/anet-summary-page`、`$anet-summary-page` | `.scratch/summary/`、Claude Code の非公開ページ、所有者限定の ChatGPT Sites |
| anet-create-issue | 選ばれた課題を 1 件 1 ファイルで記録し、一覧を作り直して書式を検証する | `$anet-create-issue` | `docs/management/issues/`、INDEX、wiki の課題区画 |
| anet-list-issues | 本版の課題を依存と WSJF で並べ、棚卸しと束ねる提案を示す。記録は変えない | `$anet-list-issues`、`$anet-list-issues 束ね max=5` | 報告 |
| anet-update-issue | 指示された状態・監理項目、AI の判定、工程の出来事に合わせた解決以外の状態を更新し、一覧を作り直して書式を検証する | `$anet-update-issue` | `docs/management/issues/`、INDEX、wiki の課題区画 |
| anet-impl-rfd | RFD と現行実装を照合し、実装計画を保存して実装・検証する。自己点検、レビューと差し戻し対応を行い、未決を示して停止する | `/anet-impl-rfd 0013_sample_prefetch_10rfd.md` | `docs/memo/*_2ximpl.md`、`docs/management/issues/`、計画に従うコード・テスト・設定・文書 |
| anet-merge-branch | main を取り込むときの衝突を一覧にし、開発者が承認したあとにブランチのワークツリーで解く | `$anet-merge-branch feature/20261125-ppo`、`/anet-merge-branch feature/20261125-ppo` | 衝突一覧と検証結果、ブランチの作業ツリーと Git index、題材の課題の対応内容 |
| anet-review | 成果物(RFD、実装計画、RFD の無い変更を含む実装)をレビューエージェント `anet-review-agent` に出し、応答を平易に言い直して示す。指摘があれば修正・再レビューの選択肢を出し、選ばれたときだけ対応する。引数が無ければ、その会話で変更したファイルが対象。明示起動のみ | `/anet-review`、`$anet-review 0087_review_agent_quality_viewpoints_10rfd.md` | 報告(応答の原文は毎回 `.scratch/` に保存する。実装のレビューでは差分も `.scratch/` に書き出す)。選ばれたときは対象の修正と再レビュー |
| anet-improve | この会話の手戻りからハーネスの改善策を選んで反映し、RFD 送りと採らなかった問題を issue へ記録する | `$anet-improve` | ハーネスの変更先、`.scratch/anet-improve/`、`docs/management/issues/`、派生一覧 |

anet-housekeeping が呼ぶ候補と対応: stats → anet-stats、wiki-lint → anet-lint-wiki、audit → anet-audit、translate → anet-translate-docs、survey → anet-survey-queue、harness-map → anet-harness-map、atlas → anet-archify-atlas。 `candidates.json` の行はその行の `skill` を呼ぶ。

anet- スキル共通の約束(対象は定常整備系。anet-housekeeping と、それが呼ぶ上の候補、`candidates.json` から呼ぶ skill): git の書き込み操作をしない(人が行う)、実行前の対象・順序の了承確認は anet-housekeeping が行い、了承後の各作業は質問して止まらない、出力先は各スキルが定める固定パスだけ、1 単位ごとに保存して途中終了しても成果が残る。出力は `reports/` 配下に置く(`docs/` は GitHub Pages に配信されるため)。公開が目的のもの(英訳 → `docs/design`、atlas → `docs/archify`、動線マップ → `docs/agents`、wiki → `docs/wiki`、課題 → `docs/management/issues`)だけは `docs/` 配下に置く。

`wiki_support.py maps` は INDEX とトピック別まとめの課題区画、ファイルと RFD 一覧を作り直す。全入力と目印を検証してから書き、区画外と wiki ログを保つ。

`wiki_support.py headers` はサマリと概念のページの YAML ヘッダと、サマリの導線を作り直す。wiki のページと作業の記録を書いたあとに実行する。

## 汎用(導入済み)

| スキル | 用途 | 出所 |
|---|---|---|
| grill-me | 計画や設計を決定木の枝ごとに問い詰め、共通理解に到達させる | mattpocock/skills(skills-lock.json) |
| handoff | 会話を別エージェントへ引き継ぐための要約文書を作る | mattpocock/skills(skills-lock.json) |
| improve-codebase-architecture | CONTEXT.md と ADR を手掛かりに deep module 化の機会を探す。anet-audit の architecture 観点が語彙を借りる | 手動コピー(lock 未登録) |
| tdd | red-green-refactor でのテスト先行開発 | 手動コピー(lock 未登録) |
| karpathy-guidelines | LLM がやりがちな過剰実装・想定の隠蔽を避ける行動指針 | 手動コピー(lock 未登録) |

## 追加と更新の手順

1. `.agents/skills/<name>/SKILL.md` を書く。frontmatter の `name` と `description` は必須で、`description` に起動条件(`$name` / `/name`)を含める。Codex の表示用に `agents/openai.yaml` を添える(`interface.display_name` / `short_description` / `default_prompt`、暗黙起動を避けるなら `policy.allow_implicit_invocation: false`)。
2. `.claude/skills/<name>/` へ丸ごとコピーする。
3. この README の表を両方で更新する。
4. 外部スキルは skills CLI で導入し、`skills-lock.json` に記録される。手動でコピーしたものは表の出所に「lock 未登録」と書く。
