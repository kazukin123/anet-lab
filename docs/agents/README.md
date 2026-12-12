# AI ハーネスの動線マップ

生成根拠: HEAD 2b0d8f9d8c3e5bc40b9000a24ff72a9fdf12cd01。2026-12-09 に入口・参照元・実体コピーを照合した。作業ツリーの未コミットの変更は反映していない。
図は日本語で書いており、Viewer UI の対応 locale ではないため `meta.locale` を省いた。固定の Viewer UI と `<html lang>` は英語になる。

## 凡例と図の索引

| 語 | 意味 |
|---|---|
| AI ハーネス | エージェント（Claude Code / Codex）の振る舞いを決めるファイル群の総体。指示・規約・設計文書・RFD/ADR/用語集・検証資材・skill・memory・CI。コード本体は含まない |
| 入口 | 条件なしに毎セッション読まれるファイル。`CLAUDE.md`、`AGENTS.md`、global の `CLAUDE.md`、memory の index |
| 条件読み | 作業の種類や領域で読むかどうかが決まる読み。入口以外の読みはすべてこれ |
| 動線 | 入口から末端（文書の章・skill・ツール）まで、エージェントがたどる参照の連なり。参照元の無い末端は「死んだ動線」 |
| shadow | 別スコープ（user-level）に同名の skill があり、project 版の代わりに起動しうる状態。Claude Code は `~/.claude/skills`、Codex は `~/.agents/skills` |
| 実体コピー | 同じスコープ内で意図して同内容を 2 実体として置いている状態（`.agents/skills` と `.claude/skills`）。同期は手作業 |

shadow は消すべき事故、実体コピーは意図した構造で同期だけが問題なので、両方を「重複」とは呼ばない。

| 順序 | 図 | 何が分かるか | 表示 | ファイル |
|---|---|---|---|---|
| 1 | 俯瞰 | 入口 → 規約 → 領域の設計文書 → テスト章 → testdata README の主経路と、周りの文書・skill・CI・ユーザー環境 | [表示](https://kazukin123.github.io/anet-lab/docs/agents/harness_map_architecture.html) | [HTML](harness_map_architecture.html) / [JSON](harness_map_architecture.archify.json) |
| 2 | 工程 | RFD の起票・再グリル・調整・実装・検証・レビュー・人間のレビューと、側枝（定常整備・Run 分析・実験記録・ビルド） | [表示](https://kazukin123.github.io/anet-lab/docs/agents/harness_map_workflow.html) | [HTML](harness_map_workflow.html) / [JSON](harness_map_workflow.archify.json) |

工程の図のレーンは、人間・精査側・起票側・実装側・共通文書の 5 本にした。設計の 3 工程（起票 → 再グリル → 調整）を 1 列に縦に積むため、精査側を起票側の上に置いた。CI のレーンを外した理由は発見事項の「欠落」に書く。

## 表 1 ノード在庫

| 種別 | パス | 読む条件 | 誰が読む | 参照元 | 根拠 |
|---|---|---|---|---|---|
| 入口 | [CLAUDE.md](../../CLAUDE.md) | 常時 | Claude | AGENTS.md:23、.agents/skills/anet-housekeeping/SKILL.md:37、.claude/skills/anet-housekeeping/SKILL.md:37 ほか 12 ファイル | AGENTS.md:23 |
| 入口 | [AGENTS.md](../../AGENTS.md) | 常時 | 人間・Claude・Codex | CLAUDE.md:4、README.md:95、.agents/hooks/commit_cue.py:5 ほか 296 ファイル | CLAUDE.md:4 |
| 規約・索引 | [README.md](../../README.md) | プロジェクトの概要と文書の置き場を引くとき（人間の入口） | 人間・Claude・Codex | docs/design/README.en.md:87、docs/design/README.jp.md:86、docs/memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md:392 ほか 59 ファイル | docs/design/README.en.md:87 |
| 規約・索引 | [docs/agents/README.md](README.md) | 工程ごとの読む条件を引くとき | 人間・Claude・Codex | README.md:97、.agents/skills/anet-housekeeping/SKILL.md:37、.claude/skills/anet-housekeeping/SKILL.md:37 ほか 17 ファイル | README.md:97 |
| 設計文書 | [docs/design/010_framework_overview.jp.md](../design/010_framework_overview.jp.md) | 拡張点を基盤の外で書けるようにするとき・全体像を引くとき | 人間・Claude・Codex | AGENTS.md:351、.agents/skills/README.md:19、.agents/skills/anet-translate-docs/SKILL.md:12 ほか 45 ファイル | AGENTS.md:351 |
| 設計文書 | [docs/design/011_source_layout.jp.md](../design/011_source_layout.jp.md) | ソース配置・公開ヘッダ・テストの置き場を変えるとき | 人間・Claude・Codex | docs/design/011_source_layout.en.md:1、docs/design/README.jp.md:37、docs/memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md:16 ほか 12 ファイル | docs/design/011_source_layout.en.md:1 |
| 設計文書 | [docs/design/020_user_guide_run.jp.md](../design/020_user_guide_run.jp.md) | Runner を起動するとき・設定ファイルを書くとき | 人間・Claude・Codex | AGENTS.md:57、README.md:29、docs/adr/0042-config-inheritance-as-differential-base.md:29 ほか 70 ファイル | AGENTS.md:57 |
| 設計文書 | [docs/design/030_user_guide_analysis.jp.md](../design/030_user_guide_analysis.jp.md) | Run を分析するとき | 人間・Claude・Codex | AGENTS.md:746、README.md:30、docs/design/010_framework_overview.jp.md:383 ほか 48 ファイル | AGENTS.md:746 |
| 設計文書 | [docs/design/040_development_environment.jp.md](../design/040_development_environment.jp.md) | ビルド・テストの環境を扱うとき・ビルドが詰まるとき | 人間・Claude・Codex | README.md:28、docs/design/010_framework_overview.jp.md:40、docs/design/020_user_guide_run.jp.md:31 ほか 19 ファイル | README.md:28 |
| 設計文書 | [docs/design/100_runtime_and_configuration.jp.md](../design/100_runtime_and_configuration.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:225、docs/design/020_user_guide_run.jp.md:111、docs/design/100_runtime_and_configuration.en.md:1 ほか 54 ファイル | docs/design/010_framework_overview.jp.md:225 |
| 設計文書 | [docs/design/110_agents_and_learning.jp.md](../design/110_agents_and_learning.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:231、docs/design/020_user_guide_run.jp.md:654、docs/design/100_runtime_and_configuration.jp.md:404 ほか 43 ファイル | docs/design/010_framework_overview.jp.md:231 |
| 設計文書 | [docs/design/115_on_policy_learning.jp.md](../design/115_on_policy_learning.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:243、docs/design/110_agents_and_learning.jp.md:21、docs/design/115_on_policy_learning.en.md:1 ほか 21 ファイル | docs/design/010_framework_overview.jp.md:243 |
| 設計文書 | [docs/design/120_environments.jp.md](../design/120_environments.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:231、docs/design/020_user_guide_run.jp.md:62、docs/design/100_runtime_and_configuration.jp.md:405 ほか 35 ファイル | docs/design/010_framework_overview.jp.md:231 |
| 設計文書 | [docs/design/130_neural_networks.jp.md](../design/130_neural_networks.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | apps/runner/config/nn.txt:371、docs/design/010_framework_overview.jp.md:255、docs/design/110_agents_and_learning.jp.md:21 ほか 59 ファイル | apps/runner/config/nn.txt:371 |
| 設計文書 | [docs/design/135_forwarder_and_perception.jp.md](../design/135_forwarder_and_perception.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/adr/0026-atari-env-single-seam-own-preprocessing.md:3、docs/archify/README.md:34、docs/design/110_agents_and_learning.jp.md:47 ほか 29 ファイル | docs/adr/0026-atari-env-single-seam-own-preprocessing.md:3 |
| 設計文書 | [docs/design/140_observability.jp.md](../design/140_observability.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | apps/runner/config/metrics_scalar.txt:12、docs/design/010_framework_overview.jp.md:89、docs/design/020_user_guide_run.jp.md:656 ほか 91 ファイル | apps/runner/config/metrics_scalar.txt:12 |
| 設計文書 | [docs/design/150_replay_buffer.jp.md](../design/150_replay_buffer.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | .agents/skills/anet-audit/SKILL.md:66、.claude/skills/anet-audit/SKILL.md:66、docs/design/010_framework_overview.jp.md:249 ほか 61 ファイル | .agents/skills/anet-audit/SKILL.md:66 |
| 設計文書 | [docs/design/160_applications_and_tools.jp.md](../design/160_applications_and_tools.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:359、docs/design/020_user_guide_run.jp.md:431、docs/design/030_user_guide_analysis.jp.md:553 ほか 61 ファイル | docs/design/010_framework_overview.jp.md:359 |
| 設計文書 | [docs/design/200_dqn_agents.jp.md](../design/200_dqn_agents.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:243、docs/design/020_user_guide_run.jp.md:534、docs/design/030_user_guide_analysis.jp.md:242 ほか 110 ファイル | docs/design/010_framework_overview.jp.md:243 |
| 設計文書 | [docs/design/210_metrics_viewer.jp.md](../design/210_metrics_viewer.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:20、docs/design/210_metrics_viewer.en.md:1、docs/design/README.jp.md:77 ほか 33 ファイル | docs/design/160_applications_and_tools.jp.md:20 |
| 設計文書 | [docs/design/212_rnd_lifelong_novelty.jp.md](../design/212_rnd_lifelong_novelty.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/140_observability.jp.md:225、docs/design/150_replay_buffer.jp.md:117、docs/design/200_dqn_agents.jp.md:48 ほか 60 ファイル | docs/design/140_observability.jp.md:225 |
| 設計文書 | [docs/design/214_value_decomposition.jp.md](../design/214_value_decomposition.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/020_user_guide_run.jp.md:104、docs/design/140_observability.jp.md:334、docs/design/200_dqn_agents.jp.md:849 ほか 32 ファイル | docs/design/020_user_guide_run.jp.md:104 |
| 設計文書 | [docs/design/216_top_episode_memory.jp.md](../design/216_top_episode_memory.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:400、docs/design/200_dqn_agents.jp.md:621、docs/design/214_value_decomposition.jp.md:78 ほか 23 ファイル | docs/design/150_replay_buffer.jp.md:400 |
| 設計文書 | [docs/design/220_atari_env.jp.md](../design/220_atari_env.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | apps/runner/config/Atari.txt:1358、docs/design/040_development_environment.jp.md:190、docs/design/220_atari_env.en.md:1 ほか 39 ファイル | apps/runner/config/Atari.txt:1358 |
| 設計文書 | [docs/design/230_ppo_agents.jp.md](../design/230_ppo_agents.jp.md) | 領域に触れる作業の前 | 人間・Claude・Codex | apps/runner/config/agent.txt:574、apps/runner/config/metrics_scalar.txt:462、docs/design/010_framework_overview.jp.md:243 ほか 23 ファイル | apps/runner/config/agent.txt:574 |
| 設計文書 | [docs/design/README.jp.md](../design/README.jp.md) | 設計文書の索引を引くとき | 人間・Claude・Codex | README.md:37、docs/management/issues/issue-20261115-3e5b77.md:19、docs/management/issues/issue-20261201-aa45d9.md:17 ほか 9 ファイル | README.md:37 |
| 用語集 | [CONTEXT.md](../../CONTEXT.md) | 新しい名前を付けるとき・別の語で呼びたくなったとき | 人間・Claude・Codex | AGENTS.md:521、README.md:51、.agents/skills/README.md:24 ほか 314 ファイル | AGENTS.md:521 |
| 規約・索引 | [docs/ownership_guideline.md](../ownership_guideline.md) | Agent 実装の所有権を変えるとき | 人間・Claude・Codex | docs/memo/done/0061_eval_slot_policy_override_10rfd.md:64、docs/memo/done/0080_harness_map_10rfd.md:30、docs/memo/done/0087_review_agent_quality_viewpoints_10rfd.md:179 ほか 5 ファイル | docs/memo/done/0061_eval_slot_policy_override_10rfd.md:64 |
| 規約・索引 | [docs/memo/README.md](../memo/README.md) | RFD の採番・工程と担当・リンク規約を引くとき | 人間・Claude・Codex | README.md:59、.agents/skills/anet-create-rfd/SKILL.md:226、.agents/skills/anet-merge-branch/SKILL.md:42 ほか 35 ファイル | README.md:59 |
| 規約・索引 | [docs/experiments/README.md](../experiments/README.md) | 実験記録を書く・読むとき | 人間・Claude・Codex | README.md:66、docs/memo/0202_wiki_accumulate_and_lookup_10rfd.md:117、docs/memo/0208_work_notes_harness_kind_summary_names_10rfd.md:81 ほか 9 ファイル | README.md:66 |
| 規約・索引 | [reports/INDEX.md](../../reports/INDEX.md) | 調査のキューを回すとき・RFD の問いで事例を確かめるとき | 人間・Claude・Codex | README.md:68、.agents/skills/README.md:20、.agents/skills/anet-create-rfd/SKILL.md:154 ほか 40 ファイル | README.md:68 |
| レビュー観点 | [docs/quality/impl.md](../quality/impl.md) | AGENTS.md「作業ごとに読むもの」の行に当たるとき | 人間・Claude・Codex | AGENTS.md:49、.agents/skills/anet-create-rfd/SKILL.md:160、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:78 ほか 112 ファイル | AGENTS.md:49 |
| レビュー観点 | [docs/quality/rfd.md](../quality/rfd.md) | RFD を書く・直すとき | 人間・Claude・Codex | AGENTS.md:52、.agents/skills/anet-create-rfd/SKILL.md:8、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:193 ほか 31 ファイル | AGENTS.md:52 |
| レビュー観点 | [docs/quality/refactor.md](../quality/refactor.md) | リファクタリングの監査のとき | 人間・Claude・Codex | .agents/skills/anet-audit/SKILL.md:18、.claude/skills/anet-audit/SKILL.md:18、docs/management/issues/issue-20261104-52ffba.md:102 ほか 70 ファイル | .agents/skills/anet-audit/SKILL.md:18 |
| プロセス契約 | [docs/process/numbering.md](../process/numbering.md) | 課題などの ID を採番するとき | 人間・Claude・Codex | .agents/skills/anet-create-issue/SKILL.md:21、.claude/skills/anet-create-issue/SKILL.md:21、docs/management/issues/README.md:11 ほか 4 ファイル | .agents/skills/anet-create-issue/SKILL.md:21 |
| プロセス契約 | [docs/process/protocol.md](../process/protocol.md) | レビューを依頼する・課題の候補を挙げるとき | 人間・Claude・Codex | .agents/skills/anet-create-issue/SKILL.md:237、.agents/skills/anet-create-rfd/SKILL.md:8、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:201 ほか 33 ファイル | .agents/skills/anet-create-issue/SKILL.md:237 |
| プロセス契約 | [docs/process/registry.md](../process/registry.md) | 成果物ごとの観点を引くとき・プロセス契約とレビューエージェントの定義を直すとき | 人間・Claude・Codex | AGENTS.md:54、.agents/skills/anet-create-issue/SKILL.md:15、.agents/skills/anet-create-rfd/SKILL.md:8 ほか 36 ファイル | AGENTS.md:54 |
| プロセス契約 | [docs/process/summary-page/README.md](../process/summary-page/README.md) | 会話のまとめページを作る・更新するとき | 人間・Claude・Codex | AGENTS.md:105、.agents/skills/anet-summary-page/SKILL.md:8、.claude/skills/anet-summary-page/SKILL.md:8 ほか 4 ファイル | AGENTS.md:105 |
| プロセス契約 | [docs/process/summary-page/grill.md](../process/summary-page/grill.md) | グリルの会話のまとめページを作るとき | 人間・Claude・Codex | docs/management/issues/issue-20261122-717309.md:59、docs/memo/0197_conversation_options_summary_page_10rfd.md:281、docs/wiki/concepts/framework/311_dev_tools.md:422 ほか 1 ファイル | docs/management/issues/issue-20261122-717309.md:59 |
| プロセス契約 | [docs/process/summary-page/exp.md](../process/summary-page/exp.md) | 実験の会話のまとめページを作るとき | 人間・Claude・Codex | docs/wiki/concepts/framework/311_dev_tools.md:420、reports/stats/stats.json:6862 | docs/wiki/concepts/framework/311_dev_tools.md:420 |
| プロセス契約 | [docs/process/summary-page/general.md](../process/summary-page/general.md) | ほかの場面のまとめページを作るとき | 人間・Claude・Codex | docs/wiki/concepts/framework/311_dev_tools.md:421、reports/stats/stats.json:6863 | docs/wiki/concepts/framework/311_dev_tools.md:421 |
| wiki | [docs/wiki/README.md](../wiki/README.md) | wiki を書く・直すとき | 人間・Claude・Codex | AGENTS.md:509、.agents/skills/anet-create-rfd/SKILL.md:154、.agents/skills/anet-improve/SKILL.md:65 ほか 41 ファイル | AGENTS.md:509 |
| wiki | [docs/wiki/index.md](../wiki/index.md) | RFD を起こす前・Run 分析の結論の前・構造を変える前 | 人間・Claude・Codex | AGENTS.md:504、README.md:40、.agents/skills/anet-create-rfd/SKILL.md:18 ほか 25 ファイル | AGENTS.md:504 |
| エージェント定義 | [.claude/agents/anet-other-model.md](../../.claude/agents/anet-other-model.md) | 別モデルの検討を頼むとき | Claude | .agents/skills/anet-create-rfd/SKILL.md:277、.claude/skills/anet-create-rfd/SKILL.md:277、docs/memo/done/0087_review_agent_quality_viewpoints_10rfd.md:399 ほか 3 ファイル | .agents/skills/anet-create-rfd/SKILL.md:277 |
| エージェント定義 | [.claude/agents/anet-review-agent.md](../../.claude/agents/anet-review-agent.md) | レビューを頼むとき | Claude | .agents/skills/anet-improve/SKILL.md:61、.claude/skills/anet-improve/SKILL.md:61、.codex/agents/anet-review-agent.toml:5 ほか 8 ファイル | .agents/skills/anet-improve/SKILL.md:61 |
| エージェント定義 | [.codex/agents/anet-review-agent.toml](../../.codex/agents/anet-review-agent.toml) | レビューを頼むとき | Codex | docs/management/issues/issue-20261123-2cda10.md:19、docs/memo/0114_findings_intake_and_fix_rfd_10rfd.md:366、docs/process/registry.md:33 ほか 2 ファイル | docs/management/issues/issue-20261123-2cda10.md:19 |
| hook | [.agents/hooks/commit_cue.py](../../.agents/hooks/commit_cue.py) | エージェントの実行時に自動で効く（読む文書ではない） | Claude・Codex（hook から） | AGENTS.md:314、.agents/hooks/commit_cue_test.py:12、.claude/settings.json:8 ほか 8 ファイル | AGENTS.md:314 |
| hook | [.agents/hooks/search_guard.py](../../.agents/hooks/search_guard.py) | エージェントの実行時に自動で効く（読む文書ではない） | Claude・Codex（hook から） | AGENTS.md:161、.agents/hooks/search_guard_test.py:11、.claude/settings.json:20 ほか 8 ファイル | AGENTS.md:161 |
| hook | [.codex/hooks.json](../../.codex/hooks.json) | エージェントの実行時に自動で効く（読む文書ではない） | Codex | .agents/hooks/commit_cue.py:6、.agents/hooks/search_guard.py:4、docs/design/160_applications_and_tools.en.md:425 ほか 4 ファイル | .agents/hooks/commit_cue.py:6 |
| hook | [.claude/settings.json](../../.claude/settings.json) | エージェントの実行時に自動で効く（読む文書ではない） | Claude | .agents/hooks/commit_cue.py:5、.agents/hooks/search_guard.py:4、docs/design/160_applications_and_tools.en.md:425 ほか 4 ファイル | .agents/hooks/commit_cue.py:5 |
| 検証資材 | [src/core/base/testdata/rfd0061/README.md](../../src/core/base/testdata/rfd0061/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/110_agents_and_learning.en.md:232、docs/design/110_agents_and_learning.jp.md:231、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:237 ほか 1 ファイル | docs/design/110_agents_and_learning.en.md:232 |
| 検証資材 | [src/core/base/testdata/rfd0072/README.md](../../src/core/base/testdata/rfd0072/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.en.md:397、docs/design/100_runtime_and_configuration.jp.md:396、docs/design/135_forwarder_and_perception.en.md:340 ほか 9 ファイル | docs/design/100_runtime_and_configuration.en.md:397 |
| 検証資材 | [src/core/base/testdata/rfd0078/README.md](../../src/core/base/testdata/rfd0078/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/150_replay_buffer.en.md:395、docs/design/150_replay_buffer.jp.md:394、reports/stats/stats.json:7068 | docs/design/150_replay_buffer.en.md:395 |
| 検証資材 | [src/core/base/testdata/rfd0082/README.md](../../src/core/base/testdata/rfd0082/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/220_atari_env.en.md:351、docs/design/220_atari_env.jp.md:382、docs/memo/0126_atari_ram_metric_distinct_and_bit_reducers_10rfd.md:219 ほか 1 ファイル | docs/design/220_atari_env.en.md:351 |
| 検証資材 | [src/core/base/testdata/rfd0084/README.md](../../src/core/base/testdata/rfd0084/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/130_neural_networks.en.md:403、docs/design/130_neural_networks.jp.md:400、docs/design/200_dqn_agents.en.md:665 ほか 5 ファイル | docs/design/130_neural_networks.en.md:403 |
| 検証資材 | [src/core/base/testdata/rfd0089/README.md](../../src/core/base/testdata/rfd0089/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/210_metrics_viewer.en.md:1146、docs/design/210_metrics_viewer.jp.md:1144、docs/memo/0196_metrics_viewer_run_comparison_10rfd.md:385 ほか 2 ファイル | docs/design/210_metrics_viewer.en.md:1146 |
| 検証資材 | [src/core/base/testdata/rfd0090/README.md](../../src/core/base/testdata/rfd0090/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/210_metrics_viewer.en.md:1139、docs/design/210_metrics_viewer.jp.md:1137、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:299 ほか 1 ファイル | docs/design/210_metrics_viewer.en.md:1139 |
| 検証資材 | [src/core/base/testdata/rfd0092/README.md](../../src/core/base/testdata/rfd0092/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/200_dqn_agents.en.md:893、docs/design/200_dqn_agents.jp.md:888、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:243 ほか 3 ファイル | docs/design/200_dqn_agents.en.md:893 |
| 検証資材 | [src/core/base/testdata/rfd0093/README.md](../../src/core/base/testdata/rfd0093/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/200_dqn_agents.en.md:849、docs/design/200_dqn_agents.jp.md:845、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:301 ほか 1 ファイル | docs/design/200_dqn_agents.en.md:849 |
| 検証資材 | [src/core/base/testdata/rfd0094/README.md](../../src/core/base/testdata/rfd0094/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.en.md:182、docs/design/100_runtime_and_configuration.jp.md:181、docs/design/140_observability.en.md:397 ほか 6 ファイル | docs/design/100_runtime_and_configuration.en.md:182 |
| 検証資材 | [src/core/base/testdata/rfd0095/README.md](../../src/core/base/testdata/rfd0095/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:442、docs/design/160_applications_and_tools.jp.md:456、docs/memo/0112_claude_memory_tidy_10rfd.md:329 ほか 2 ファイル | docs/design/160_applications_and_tools.en.md:442 |
| 検証資材 | [src/core/base/testdata/rfd0097/README.md](../../src/core/base/testdata/rfd0097/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/120_environments.en.md:281、docs/design/120_environments.jp.md:281、docs/design/135_forwarder_and_perception.en.md:340 ほか 5 ファイル | docs/design/120_environments.en.md:281 |
| 検証資材 | [src/core/base/testdata/rfd0098/README.md](../../src/core/base/testdata/rfd0098/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/140_observability.en.md:419、docs/design/140_observability.jp.md:418、docs/design/150_replay_buffer.en.md:378 ほか 14 ファイル | docs/design/140_observability.en.md:419 |
| 検証資材 | [src/core/base/testdata/rfd0099/README.md](../../src/core/base/testdata/rfd0099/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/220_atari_env.en.md:349、docs/design/220_atari_env.jp.md:380、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:251 ほか 1 ファイル | docs/design/220_atari_env.en.md:349 |
| 検証資材 | [src/core/base/testdata/rfd0100/README.md](../../src/core/base/testdata/rfd0100/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/120_environments.en.md:293、docs/design/120_environments.jp.md:283、docs/memo/done/0102_gridmaze_seed_mode_10rfd.md:112 ほか 1 ファイル | docs/design/120_environments.en.md:293 |
| 検証資材 | [src/core/base/testdata/rfd0101/README.md](../../src/core/base/testdata/rfd0101/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/150_replay_buffer.en.md:376、docs/design/150_replay_buffer.jp.md:375、docs/design/200_dqn_agents.en.md:875 ほか 2 ファイル | docs/design/150_replay_buffer.en.md:376 |
| 検証資材 | [src/core/base/testdata/rfd0102/README.md](../../src/core/base/testdata/rfd0102/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/120_environments.en.md:295、docs/design/120_environments.jp.md:295、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:253 ほか 1 ファイル | docs/design/120_environments.en.md:295 |
| 検証資材 | [src/core/base/testdata/rfd0103/README.md](../../src/core/base/testdata/rfd0103/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/140_observability.en.md:417、docs/design/140_observability.jp.md:416、docs/design/200_dqn_agents.en.md:574 ほか 15 ファイル | docs/design/140_observability.en.md:417 |
| 検証資材 | [src/core/base/testdata/rfd0104/README.md](../../src/core/base/testdata/rfd0104/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/110_agents_and_learning.en.md:170、docs/design/110_agents_and_learning.jp.md:169、docs/design/140_observability.en.md:409 ほか 8 ファイル | docs/design/110_agents_and_learning.en.md:170 |
| 検証資材 | [src/core/base/testdata/rfd0105/README.md](../../src/core/base/testdata/rfd0105/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:146、docs/design/160_applications_and_tools.jp.md:156、docs/memo/0122_small_refactor_and_test_gap_fixes_10rfd.md:366 ほか 3 ファイル | docs/design/160_applications_and_tools.en.md:146 |
| 検証資材 | [src/core/base/testdata/rfd0106/README.md](../../src/core/base/testdata/rfd0106/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/200_dqn_agents.en.md:869、docs/design/200_dqn_agents.jp.md:865、docs/experiments/default-dqn/atari/2026-10-29_temporl-skip-forward-stage0.md:294 ほか 1 ファイル | docs/design/200_dqn_agents.en.md:869 |
| 検証資材 | [src/core/base/testdata/rfd0109/README.md](../../src/core/base/testdata/rfd0109/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:438、docs/design/160_applications_and_tools.jp.md:452、docs/memo/0122_small_refactor_and_test_gap_fixes_10rfd.md:296 ほか 4 ファイル | docs/design/160_applications_and_tools.en.md:438 |
| 検証資材 | [src/core/base/testdata/rfd0110/README.md](../../src/core/base/testdata/rfd0110/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:436、docs/design/160_applications_and_tools.jp.md:450、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:259 ほか 3 ファイル | docs/design/160_applications_and_tools.en.md:436 |
| 検証資材 | [src/core/base/testdata/rfd0111/README.md](../../src/core/base/testdata/rfd0111/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/210_metrics_viewer.en.md:1117、docs/design/210_metrics_viewer.jp.md:1115、reports/stats/stats.json:7090 | docs/design/210_metrics_viewer.en.md:1117 |
| 検証資材 | [src/core/base/testdata/rfd0114/README.md](../../src/core/base/testdata/rfd0114/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:434、docs/design/160_applications_and_tools.jp.md:448、docs/memo/0120_issue_work_type_and_rfd_link_10rfd.md:214 ほか 3 ファイル | docs/design/160_applications_and_tools.en.md:434 |
| 検証資材 | [src/core/base/testdata/rfd0115/README.md](../../src/core/base/testdata/rfd0115/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/120_environments.en.md:269、docs/design/120_environments.jp.md:269、docs/design/140_observability.en.md:484 ほか 4 ファイル | docs/design/120_environments.en.md:269 |
| 検証資材 | [src/core/base/testdata/rfd0116/README.md](../../src/core/base/testdata/rfd0116/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/200_dqn_agents.en.md:867、docs/design/200_dqn_agents.jp.md:863、docs/design/212_rnd_lifelong_novelty.en.md:382 ほか 9 ファイル | docs/design/200_dqn_agents.en.md:867 |
| 検証資材 | [src/core/base/testdata/rfd0117/README.md](../../src/core/base/testdata/rfd0117/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.en.md:385、docs/design/100_runtime_and_configuration.jp.md:384、docs/design/130_neural_networks.en.md:390 ほか 10 ファイル | docs/design/100_runtime_and_configuration.en.md:385 |
| 検証資材 | [src/core/base/testdata/rfd0121/README.md](../../src/core/base/testdata/rfd0121/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/150_replay_buffer.en.md:371、docs/design/150_replay_buffer.jp.md:370、docs/design/200_dqn_agents.en.md:861 ほか 10 ファイル | docs/design/150_replay_buffer.en.md:371 |
| 検証資材 | [src/core/base/testdata/rfd0122/README.md](../../src/core/base/testdata/rfd0122/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:432、docs/design/160_applications_and_tools.jp.md:446、docs/memo/0125_dqn_learner_update_skeleton_10rfd.md:117 ほか 2 ファイル | docs/design/160_applications_and_tools.en.md:432 |
| 検証資材 | [src/core/base/testdata/rfd0123/README.md](../../src/core/base/testdata/rfd0123/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.en.md:380、docs/design/212_rnd_lifelong_novelty.jp.md:379、docs/memo/0123_rnd_intrinsic_reward_scale_10rfd.md:424 ほか 3 ファイル | docs/design/212_rnd_lifelong_novelty.en.md:380 |
| 検証資材 | [src/core/base/testdata/rfd0125/README.md](../../src/core/base/testdata/rfd0125/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/200_dqn_agents.en.md:865、docs/design/200_dqn_agents.jp.md:861、docs/management/issues/issue-20261103-ab98b7.md:67 ほか 3 ファイル | docs/design/200_dqn_agents.en.md:865 |
| 検証資材 | [src/core/base/testdata/rfd0127/README.md](../../src/core/base/testdata/rfd0127/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/140_observability.en.md:482、docs/design/140_observability.jp.md:481、docs/design/212_rnd_lifelong_novelty.en.md:421 ほか 6 ファイル | docs/design/140_observability.en.md:482 |
| 検証資材 | [src/core/base/testdata/rfd0128/README.md](../../src/core/base/testdata/rfd0128/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/150_replay_buffer.en.md:373、docs/design/150_replay_buffer.jp.md:372、docs/design/200_dqn_agents.en.md:863 ほか 12 ファイル | docs/design/150_replay_buffer.en.md:373 |
| 検証資材 | [src/core/base/testdata/rfd0130/README.md](../../src/core/base/testdata/rfd0130/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.en.md:374、docs/design/212_rnd_lifelong_novelty.jp.md:373、docs/memo/0130_rnd_estimate_statistics_perf_10rfd.md:770 ほか 4 ファイル | docs/design/212_rnd_lifelong_novelty.en.md:374 |
| 検証資材 | [src/core/base/testdata/rfd0158/README.md](../../src/core/base/testdata/rfd0158/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/140_observability.en.md:501、docs/design/140_observability.jp.md:500、docs/memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md:69 ほか 1 ファイル | docs/design/140_observability.en.md:501 |
| 検証資材 | [src/core/base/testdata/rfd0170/README.md](../../src/core/base/testdata/rfd0170/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/130_neural_networks.en.md:407、docs/design/130_neural_networks.jp.md:404、docs/design/140_observability.en.md:486 ほか 3 ファイル | docs/design/130_neural_networks.en.md:407 |
| 検証資材 | [src/core/base/testdata/rfd0182/README.md](../../src/core/base/testdata/rfd0182/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/011_source_layout.en.md:24、docs/design/011_source_layout.jp.md:23、docs/design/200_dqn_agents.en.md:859 ほか 3 ファイル | docs/design/011_source_layout.en.md:24 |
| 検証資材 | [src/core/base/testdata/rfd0191/README.md](../../src/core/base/testdata/rfd0191/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.en.md:372、docs/design/212_rnd_lifelong_novelty.jp.md:371、docs/memo/0191_rnd_raw_error_and_recent_learning_20impl.md:37 ほか 3 ファイル | docs/design/212_rnd_lifelong_novelty.en.md:372 |
| 検証資材 | [src/core/base/testdata/rfd0194/README.md](../../src/core/base/testdata/rfd0194/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.en.md:386、docs/design/100_runtime_and_configuration.jp.md:385、docs/memo/0191_rnd_raw_error_and_recent_learning_10rfd.md:788 ほか 2 ファイル | docs/design/100_runtime_and_configuration.en.md:386 |
| 検証資材 | [src/core/base/testdata/rfd0201/README.md](../../src/core/base/testdata/rfd0201/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/216_top_episode_memory.en.md:149、docs/design/216_top_episode_memory.jp.md:148、docs/memo/0201_top_episode_memory_sil_lower_bound_20impl.md:49 ほか 1 ファイル | docs/design/216_top_episode_memory.en.md:149 |
| 検証資材 | [src/core/base/testdata/rfd0202/README.md](../../src/core/base/testdata/rfd0202/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/160_applications_and_tools.en.md:443、docs/design/160_applications_and_tools.jp.md:457、docs/memo/0203_wiki_page_yaml_header_10rfd.md:316 ほか 3 ファイル | docs/design/160_applications_and_tools.en.md:443 |
| 検証資材 | [src/core/base/testdata/rfd0211/README.md](../../src/core/base/testdata/rfd0211/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/120_environments.en.md:265、docs/design/120_environments.jp.md:265、docs/design/130_neural_networks.en.md:386 ほか 5 ファイル | docs/design/120_environments.en.md:265 |
| 検証資材 | [src/core/base/testdata/rfd0215/README.md](../../src/core/base/testdata/rfd0215/README.md) | MuZero の行動・勾配・更新を変更の前後で比べるとき。設計文書のテスト章からは引かれていない | 人間・Claude・Codex | docs/memo/0215_muzero_audit_fixes_20impl.md:52 | docs/memo/0215_muzero_audit_fixes_20impl.md:52 |
| 検証資材 | [src/core/base/testdata/rfd0218/README.md](../../src/core/base/testdata/rfd0218/README.md) | 該当領域の検証。設計文書のテスト章から引く | 人間・Claude・Codex | docs/design/216_top_episode_memory.en.md:109、docs/design/216_top_episode_memory.jp.md:108、docs/memo/0218_top_episode_shorter_on_tie_20impl.md:56 | docs/design/216_top_episode_memory.en.md:109 |
| CI | [.github/workflows/gemini_ai_review.yml](../../.github/workflows/gemini_ai_review.yml) | ビルド・配信・CI を直すとき | 人間・Claude・Codex | docs/memo/0156_cicd_improvement_10rfd.md:7、docs/wiki/concepts/framework/311_dev_tools.md:383、reports/stats/stats.json:11706 | docs/memo/0156_cicd_improvement_10rfd.md:7 |
| CI | [.github/workflows/pages.yml](../../.github/workflows/pages.yml) | ビルド・配信・CI を直すとき | 人間・Claude・Codex | .agents/skills/anet-translate-docs/SKILL.md:8、.claude/skills/anet-translate-docs/SKILL.md:8、docs/memo/0156_cicd_improvement_10rfd.md:7 ほか 6 ファイル | .agents/skills/anet-translate-docs/SKILL.md:8 |
| CI | [.github/workflows/release.yml](../../.github/workflows/release.yml) | ビルド・配信・CI を直すとき | 人間・Claude・Codex | docs/adr/0017-release-zip-mirrors-repo-layout.md:16、docs/management/issues/issue-20261103-554849.md:41、docs/management/issues/issue-20261103-b13ed2.md:33 ほか 13 ファイル | docs/adr/0017-release-zip-mirrors-repo-layout.md:16 |
| CI | [.github/workflows/windows-ci.yml](../../.github/workflows/windows-ci.yml) | ビルド・配信・CI を直すとき | 人間・Claude・Codex | README.md:3、.github/workflows/release.yml:56、docs/design/040_development_environment.en.md:46 ほか 10 ファイル | README.md:3 |
| Python tool | [apps/tools/atari5.py](../../apps/tools/atari5.py) | Atari-5 を 1 つのベンチマークとして読むとき | 人間・Claude・Codex | AGENTS.md:771、docs/experiments/default-dqn/atari/2026-09-21_realtime-profile-atari5.md:17、docs/memo/0108_metrics_tag_numbering_10rfd.md:21 ほか 6 ファイル | AGENTS.md:771 |
| Python tool | [apps/tools/compress_workspace_metrics_test.py](../../apps/tools/compress_workspace_metrics_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:589、docs/wiki/concepts/framework/311_dev_tools.md:393、reports/stats/stats.json:6002 | AGENTS.md:589 |
| Python tool | [apps/tools/inspect_run.py](../../apps/tools/inspect_run.py) | Run を分析するとき | 人間・Claude・Codex | AGENTS.md:736、CHANGELOG.md:213、apps/tools/atari5.py:15 ほか 73 ファイル | AGENTS.md:736 |
| Python tool | [apps/tools/inspect_run_test.py](../../apps/tools/inspect_run_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:592、docs/memo/0081_evalpanel_episode_trace_10rfd.md:150、docs/memo/0108_metrics_tag_numbering_10rfd.md:51 ほか 20 ファイル | AGENTS.md:592 |
| Python tool | [apps/tools/metrics_source_test.py](../../apps/tools/metrics_source_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:591、docs/memo/0214_core_tools_viewer_audit_fixes_10rfd.md:323、docs/memo/done/0054_inspect_run_20impl.md:183 ほか 3 ファイル | AGENTS.md:591 |
| Python tool | [apps/tools/mlflow_bridge.py](../../apps/tools/mlflow_bridge.py) | Run フォルダ名の規約を変えるとき | 人間・Claude・Codex | AGENTS.md:685、apps/41_mlflow_bridge.bat:38、apps/tools/resolve_workspace_test.ps1:137 ほか 5 ファイル | AGENTS.md:685 |
| Python tool | [apps/tools/mlflow_bridge_test.py](../../apps/tools/mlflow_bridge_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:590、docs/memo/done/0046_workspace_20impl.md:30、docs/wiki/concepts/framework/311_dev_tools.md:398 ほか 1 ファイル | AGENTS.md:590 |
| Python tool | [apps/tools/optuna_metrics_gzip_test.py](../../apps/tools/optuna_metrics_gzip_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:595、docs/management/issues/issue-20261128-f0f3b8.md:40、docs/management/issues/issue-20261201-a50734.md:38 ほか 6 ファイル | AGENTS.md:595 |
| Python tool | [apps/tools/optuna_workspace_test.py](../../apps/tools/optuna_workspace_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:594、docs/management/issues/issue-20261128-f0f3b8.md:40、docs/management/issues/issue-20261201-f238d4.md:50 ほか 8 ファイル | AGENTS.md:594 |
| Python tool | [apps/tools/tb_bridge_test.py](../../apps/tools/tb_bridge_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:593、docs/wiki/concepts/framework/311_dev_tools.md:407、reports/stats/stats.json:6021 | AGENTS.md:593 |
| Python tool | [reports/tools/stage_issue_memos.py](../../reports/tools/stage_issue_memos.py) | コミットの準備で課題のメモを部分ステージするとき | 人間・Claude・Codex | AGENTS.md:237、.agents/skills/README.md:23、.agents/skills/anet-create-issue/SKILL.md:220 ほか 11 ファイル | AGENTS.md:237 |
| Python tool | [reports/tools/wiki_support.py](../../reports/tools/wiki_support.py) | wiki のページを書く・検査するとき | 人間・Claude・Codex | AGENTS.md:508、.agents/skills/README.md:38、.agents/skills/anet-audit/SKILL.md:34 ほか 114 ファイル | AGENTS.md:508 |
| 設計の記録 | [docs/adr](../adr)（105 件） | 契約・構造を変えるとき。ファイル名の決定文を領域の語で絞る | 人間・Claude・Codex | AGENTS.md:473、README.md:60、.agents/skills/README.md:24 ほか 197 ファイル | AGENTS.md:473 |
| 指示文書 | [docs/memo](../memo)（直下 171・done 240・frozen 6・dropped 2） | RFD は指示、状態と順序は課題。過去の保管場所も検索する | 人間・Claude・Codex | README.md:59、.agents/skills/README.md:24、.agents/skills/anet-create-issue/SKILL.md:105 ほか 461 ファイル | README.md:59 |
| 課題記録 | [docs/management/issues](../management/issues)（単票 370 件） | 課題の一覧・起票・判定、RFD の起票と実装の完了 | 人間・Claude・Codex | AGENTS.md:249、README.md:58、.agents/skills/README.md:18 ほか 45 ファイル | AGENTS.md:249 |

## 表 2 作業から読む文書

| これから何をするか | 読むもの（文書と章） | 読まなくてよいとき | 根拠 |
|---|---|---|---|
| C++ を書く・直す | docs/quality/impl.md の「C++ コード」「名前」「コメントと TODO」「計測」「GetScalar」「所有権」「ログ」「失敗の扱い」 | C++ を変えないとき | AGENTS.md:49「作業ごとに読むもの」 |
| Python・Java・PowerShell を書く・直す | docs/quality/impl.md の「コメントと TODO」「ログ」 | 該当の言語を変えないとき | AGENTS.md:50 |
| 公開ヘッダ・ライブラリの境界・テストの置き場を変える | AGENTS.md「基本方針」の公開ヘッダと置き場の 6 行、docs/design/011_source_layout.jp.md、010 の「4.3 拡張点」 | 既存の境界の中で書くとき | AGENTS.md:348、docs/design/README.jp.md:37、docs/design/010_framework_overview.jp.md:157 |
| 設定ファイルを書く・直す（番号付きの bat の `run.$` を含む） | docs/quality/impl.md の「設定ファイル」「名前」、020 の「3.6 どのファイルに何を書くか」「3.7 例」、`src/core/base/testdata/rfd0072/check_default_leaves.py` | 設定を変えないとき。設定の変更は実装の工程の中で同時に直す | AGENTS.md:51・61、docs/design/020_user_guide_run.jp.md:291・307 |
| 設計・直し方・決まりの案を出す | AGENTS.md「別案の書き方」「AI エージェントの概念説明ルール」（入口の中）、直す対象の行が指すレビュー観点 | 今の決まりや成果物から外れる案が無いとき。成果物の文書と、サブエージェントとして返す応答には書かない | AGENTS.md:109・58 |
| RFD を起票する（グリル） | `anet-create-rfd`、docs/quality/rfd.md、impl.md の「名前」、wiki の目録と題材のトピック別まとめ、会話のまとめページ（`anet-summary-page`、docs/process/summary-page/grill.md）、事例を確かめる問いではサーベイの索引（reports/INDEX.md） | 実装だけの工程。RFD が要りそうなだけのときは始めず、課題と暫定 RFD の起票を提案して了承を待つ | AGENTS.md:52・501・103・180、.agents/skills/anet-create-rfd/SKILL.md、docs/memo/README.md、docs/process/summary-page/README.md「場面の一覧」 |
| RFD を再グリルする（精査） | `anet-create-rfd` に既存の RFD を渡す。docs/quality/rfd.md、RFD 冒頭の改訂履歴 | 起票と同じ枠では再グリルを置き換えない | docs/memo/README.md:38 |
| 調整する | 人間が裁定し、必要ならエージェント間を仲介する。RFD は self-contained に保つ | - | docs/memo/README.md:39・46 |
| 実装計画を作る | `anet-impl-rfd`、RFD、`anet-impl-rfd/RFD-IMPLEMENTATION.md`、impl.md の「実装計画」 | skill の実行そのものを計画に代える RFD | docs/memo/README.md:40、.agents/skills/anet-impl-rfd/SKILL.md:30 |
| 編集前の条件読み（契約・構造を変える） | AGENTS.md「# 設計・契約を変えるとき」の群、関連する設計文書、ADR（ファイル名で絞る）、wiki のトピック別まとめ | バグ修正・テスト追加・ログ追加・既存 RFD に沿う実装 | AGENTS.md:471・502・152 |
| ユーザーの判断を RFD の工程の外で規約・コード・設定・プロセスに入れる | AGENTS.md「設計判断の記録(ADR)を起こす条件」、`anet-create-rfd/ADR-FORMAT.md` の「When to offer an ADR」 | RFD の工程の中（`anet-create-rfd`・`anet-impl-rfd` が扱う）、設計の判断が要らない「この場で直す」 | AGENTS.md:492、.agents/skills/anet-create-rfd/ADR-FORMAT.md:29 |
| 新しい名前を付ける | CONTEXT.md（`_Avoid_` を含む）、impl.md の「名前」、AGENTS.md「AI エージェントの応答言語ルール」の避ける語の表 | 日常の実装・修正 | AGENTS.md:521・69 |
| 検証する | 領域の設計文書のテスト章 → `src/core/base/testdata/rfdNNNN/README.md`、AGENTS.md「検証」の標準手順 | 対象外の検証は理由を明記する | AGENTS.md:567 |
| ビルドが詰まる | docs/design/040_development_environment.jp.md の「6. CLI によるビルド・テスト」「8. トラブルシューティング」、AGENTS.md「AI エージェントでのビルド注意事項 (Windows/MSVC)」 | ビルドしない作業 | AGENTS.md:535・608、docs/design/040_development_environment.jp.md:364・498 |
| レビューする | `anet-review` → `anet-review-agent`、docs/process/protocol.md、docs/process/registry.md、rfd.md / impl.md | 対象が無いとき | docs/memo/README.md:42・48〜54 |
| 人間のレビュー・コミットの準備 | `anet-prepare-commit`、AGENTS.md「Git 操作・コミットメッセージルール」 | サブエージェントのとき、工程の途中 | docs/memo/README.md:43、AGENTS.md:233 |
| 設計文書・ユーザーガイドを書く | impl.md の「検証と報告」 | - | AGENTS.md:53 |
| AGENTS.md・レビュー観点・プロセス契約・エージェント定義を直す（直し方の案を出す） | impl.md の「検証と報告」、直す観点の「位置づけ」、registry.md の「読み替え表」の前文 | - | AGENTS.md:54 |
| skill を書く・直す | impl.md の「skill」、`.agents/skills/README.md` | - | AGENTS.md:55 |
| 手戻りからハーネスを直す | `anet-improve` | 明示起動か、`anet-create-rfd`・`anet-impl-rfd` の完了報告の候補で選ばれたとき以外 | .agents/skills/README.md:32 |
| 会話のまとめページを作る・更新する | `anet-summary-page`、docs/process/summary-page/README.md と場面ごとの指針（grill.md・exp.md・general.md） | 場面の一覧の始める時機に当たらず、頼まれてもいないとき | AGENTS.md:105・104、docs/process/summary-page/README.md「場面の一覧」 |
| Runner を起動する（smoke・Run・bat） | 020 の「2.3 最初に確認する設定」「3.8 確認方法とよくあるエラー」「4.1 標準起動」 | この行による自己点検は無い | AGENTS.md:57・60、docs/design/020_user_guide_run.jp.md:45・372・398 |
| Run を分析する | 030（「6. `inspect_run.py`でRunを検査・抽出する」）、`inspect_run.py`、Atari-5 なら `atari5.py`、wiki の目録 | Run 名だけの提示も分析の依頼として扱う | AGENTS.md:742、docs/design/030_user_guide_analysis.jp.md:369 |
| 実験記録を書く | AGENTS.md「実験記録と実効 config の保存ルール」、docs/experiments/README.md | tmp 付き・評価専用の Run の config は複製しない | AGENTS.md:710・729 |
| 開発者の判断を記録する | AGENTS.md「発言の記録の基準」と wiki の記録先 | 対象となる発言がないとき | AGENTS.md:511「発言の記録の基準」 |
| 課題を扱う | `anet-create-issue`・`anet-list-issues`・`anet-update-issue`、docs/process/numbering.md | 工程の途中の未決はまず作業記録へ貯める | .agents/skills/anet-create-issue/SKILL.md:21 |
| 調査（サーベイ・論文解説）をする | `anet-survey-queue`、reports/INDEX.md。`survey` か `paper-details` の skill が要る | 済みのサーベイで答えが足りるとき | .agents/skills/anet-survey-queue/SKILL.md:10、.agents/skills/README.md |
| 定常整備をする | `anet-housekeeping` → 統計・wiki 検査・監査・翻訳・調査・動線マップ・atlas の各 skill | - | .agents/skills/anet-housekeeping/SKILL.md:30、.agents/skills/README.md:34 |

工程の図で畳んだ工程: 「計画・実装」は実装計画・編集前の条件読み・編集・設定の同時更新、「検証」は設計文書のテスト章と testdata の README、「人のレビュー」は人間のレビューとコミット。

## 表 3 AGENTS.md の節の配置

| 節名 | 行数 | 分類 | 移設先候補 | 根拠 |
|---|---:|---|---|---|
| Viewing UTF-8 Japanese Text in AI Agent Terminals on Windows | 23 | 常時必要 | 入口に残す（文字化けしたまま入口を読まないため） | AGENTS.md:3 |
| プロジェクト概要 | 17 | 常時必要 | 入口に残す | AGENTS.md:28 |
| 作業ごとに読むもの | 19 | 常時必要 | 入口に残す | AGENTS.md:45 |
| AI エージェントの応答言語ルール | 31 | 常時必要 | 入口に残す（避ける語の表は RFD と実装の観点の検索の正本を兼ねる） | AGENTS.md:64 |
| AI エージェントの概念説明ルール | 14 | 常時必要 | 入口に残す（会話のまとめページの始める時機の 2 行を含む。どの会話にも当てる） | AGENTS.md:95 |
| 別案の書き方 | 10 | 常時必要 | 入口に残す（案を出すどの応答にも当てる） | AGENTS.md:109 |
| 人間へ提示するコマンドの書き方 | 30 | 常時必要 | 入口に残す（群の見出しによる。要るのはコマンドを示す応答だけ） | AGENTS.md:119 |
| AI エージェントの作業ルール | 40 | 常時必要 | 入口に残す（「RFD が要りそうなとき」の 5 行を含む） | AGENTS.md:149 |
| LLM コーディング規律 (karpathy-guidelines) | 11 | 常時必要 | 入口に残す（群の見出しによる。全文は karpathy-guidelines の skill にある） | AGENTS.md:189 |
| 編集しない・慎重に扱う領域 | 12 | 常時必要 | 入口に残す | AGENTS.md:200 |
| 改行と文字コード | 9 | 常時必要 | 入口に残す（群の見出しによる。要るのはファイルを書くときだけ） | AGENTS.md:212 |
| 長時間のビルド・テスト・バッチ検証 | 12 | 常時必要 | 入口に残す（群の見出しによる。要るのは長時間の処理を流すときだけ） | AGENTS.md:221 |
| Git 操作・コミットメッセージルール | 109 | 常時必要 | 入口に残す。うちコミットメッセージの書き方と Topic の表の 69 行（AGENTS.md:236〜304）は、RFD0199 の U4 が docs/rules/commit-message.md へ移す候補にする（暫定） | AGENTS.md:233 |
| 基本方針 | 18 | 条件付き | RFD0199 の暫定の既定は移さない（U3）。公開ヘッダ・テストの置き場の行は docs/design/011_source_layout.jp.md と重なる | AGENTS.md:344 |
| クリーンブレーク方針 | 23 | 条件付き | RFD0199 の暫定の既定は移さない（U3。ADR 0061 が原則の移設を退けた） | AGENTS.md:362 |
| 汎用機構と利用側の責任境界 | 42 | 条件付き | RFD0199 の暫定の既定は移さない（U3） | AGENTS.md:385 |
| Fail-Fast 原則 | 30 | 条件付き | RFD0199 の暫定の既定は移さない（U3。ADR 0061 が原則の移設を退けた）。移すなら docs/quality/impl.md の「失敗の扱い」 | AGENTS.md:427 |
| 設定値の扱い | 14 | 条件付き | RFD0199 の暫定の既定は移さない（U3。ADR 0061 が原則の移設を退けた）。移すなら docs/quality/impl.md の「設定ファイル」 | AGENTS.md:457 |
| 設計判断の記録(ADR)を読む条件 | 21 | 条件付き | RFD0199 の暫定の既定は移さない（U3） | AGENTS.md:471 |
| 設計判断の記録(ADR)を起こす条件 | 10 | 条件付き | RFD0199 の暫定の既定は移さない（U3）。移すなら .agents/skills/anet-create-rfd/ADR-FORMAT.md | AGENTS.md:492 |
| wiki(docs/wiki)を引く条件 | 9 | 条件付き | RFD0199 の暫定の既定は移さない（U3）。移すなら docs/wiki/README.md（読む条件は入口に残す） | AGENTS.md:502 |
| 発言の記録の基準 | 10 | 条件付き | wiki の記録手順 | AGENTS.md:511 |
| 用語(CONTEXT.md)を引く条件 | 12 | 条件付き | RFD0199 の暫定の既定は移さない（U3）。移すなら docs/quality/impl.md の「名前」 | AGENTS.md:521 |
| ビルド | 32 | 条件付き | docs/rules/build.md（RFD0199 の U1。暫定） | AGENTS.md:535 |
| 検証 | 34 | 条件付き | docs/rules/build.md（RFD0199 の U1。暫定。docs/quality/impl.md と比べる案がある） | AGENTS.md:567 |
| Python 補助ツールの実行 | 22 | 条件付き | docs/rules/build.md（RFD0199 の U1。暫定） | AGENTS.md:601 |
| AI エージェントでのビルド注意事項 (Windows/MSVC) | 49 | 条件付き | docs/rules/build.md（RFD0199 の U1。暫定） | AGENTS.md:623 |
| Run 命名・後片付けルール | 36 | 条件付き | docs/rules/run.md（RFD0199 の U2。暫定） | AGENTS.md:674 |
| 実験記録と実効 config の保存ルール | 32 | 条件付き | docs/rules/run.md（RFD0199 の U2。暫定） | AGENTS.md:710 |
| AI エージェントのRun結果分析ルール | 53 | 条件付き | docs/rules/run.md（RFD0199 の U2。暫定） | AGENTS.md:742 |
| 集計 | 全 30 節・784 行 | 条件付き 17 節・447 行 | 移設候補（どの作業からも到達しない節は 0） | AGENTS.md の `##` 見出し |

## 表 4 skill 在庫

user-level にしかない skill は、Claude 側（`~/.claude/skills`）に 37 本、Codex 側（`~/.agents/skills`）に 42 本ある。名前は個人版に記録した。

| 名前 | ファイル | 所在 | 実体コピーの同期 | shadow（Claude 側 / Codex 側） | Codex 表示名 | 根拠 |
|---|---|---|---|---|---|---|
| README.md | README.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/README.md・.claude/skills/README.md |
| anet-archify-atlas | anet-archify-atlas/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/SKILL.md・.claude/skills/anet-archify-atlas/SKILL.md |
| anet-archify-atlas | anet-archify-atlas/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/agents/openai.yaml・.claude/skills/anet-archify-atlas/agents/openai.yaml |
| anet-archify-atlas | anet-archify-atlas/references/atlas-contract.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/references/atlas-contract.md・.claude/skills/anet-archify-atlas/references/atlas-contract.md |
| anet-audit | anet-audit/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-audit/SKILL.md・.claude/skills/anet-audit/SKILL.md |
| anet-audit | anet-audit/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-audit/agents/openai.yaml・.claude/skills/anet-audit/agents/openai.yaml |
| anet-create-issue | anet-create-issue/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-issue/SKILL.md・.claude/skills/anet-create-issue/SKILL.md |
| anet-create-issue | anet-create-issue/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-issue/agents/openai.yaml・.claude/skills/anet-create-issue/agents/openai.yaml |
| anet-create-rfd | anet-create-rfd/ADR-FORMAT.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/ADR-FORMAT.md・.claude/skills/anet-create-rfd/ADR-FORMAT.md |
| anet-create-rfd | anet-create-rfd/CONTEXT-FORMAT.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/CONTEXT-FORMAT.md・.claude/skills/anet-create-rfd/CONTEXT-FORMAT.md |
| anet-create-rfd | anet-create-rfd/OTHER-MODEL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/OTHER-MODEL.md・.claude/skills/anet-create-rfd/OTHER-MODEL.md |
| anet-create-rfd | anet-create-rfd/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/SKILL.md・.claude/skills/anet-create-rfd/SKILL.md |
| anet-create-rfd | anet-create-rfd/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/agents/openai.yaml・.claude/skills/anet-create-rfd/agents/openai.yaml |
| anet-harness-map | anet-harness-map/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/SKILL.md・.claude/skills/anet-harness-map/SKILL.md |
| anet-harness-map | anet-harness-map/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/agents/openai.yaml・.claude/skills/anet-harness-map/agents/openai.yaml |
| anet-harness-map | anet-harness-map/references/harness-map-contract.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/references/harness-map-contract.md・.claude/skills/anet-harness-map/references/harness-map-contract.md |
| anet-housekeeping | anet-housekeeping/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-housekeeping/SKILL.md・.claude/skills/anet-housekeeping/SKILL.md |
| anet-housekeeping | anet-housekeeping/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-housekeeping/agents/openai.yaml・.claude/skills/anet-housekeeping/agents/openai.yaml |
| anet-impl-rfd | anet-impl-rfd/RFD-IMPLEMENTATION.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md・.claude/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md |
| anet-impl-rfd | anet-impl-rfd/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/anet-impl-rfd/SKILL.md・.claude/skills/anet-impl-rfd/SKILL.md |
| anet-improve | anet-improve/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-improve/SKILL.md・.claude/skills/anet-improve/SKILL.md |
| anet-improve | anet-improve/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-improve/agents/openai.yaml・.claude/skills/anet-improve/agents/openai.yaml |
| anet-ingest-wiki | anet-ingest-wiki/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-ingest-wiki/SKILL.md・.claude/skills/anet-ingest-wiki/SKILL.md |
| anet-ingest-wiki | anet-ingest-wiki/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-ingest-wiki/agents/openai.yaml・.claude/skills/anet-ingest-wiki/agents/openai.yaml |
| anet-lint-wiki | anet-lint-wiki/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-lint-wiki/SKILL.md・.claude/skills/anet-lint-wiki/SKILL.md |
| anet-lint-wiki | anet-lint-wiki/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-lint-wiki/agents/openai.yaml・.claude/skills/anet-lint-wiki/agents/openai.yaml |
| anet-list-issues | anet-list-issues/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-list-issues/SKILL.md・.claude/skills/anet-list-issues/SKILL.md |
| anet-list-issues | anet-list-issues/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-list-issues/agents/openai.yaml・.claude/skills/anet-list-issues/agents/openai.yaml |
| anet-merge-branch | anet-merge-branch/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-merge-branch/SKILL.md・.claude/skills/anet-merge-branch/SKILL.md |
| anet-merge-branch | anet-merge-branch/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-merge-branch/agents/openai.yaml・.claude/skills/anet-merge-branch/agents/openai.yaml |
| anet-prepare-commit | anet-prepare-commit/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit/SKILL.md・.claude/skills/anet-prepare-commit/SKILL.md |
| anet-prepare-commit | anet-prepare-commit/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit/agents/openai.yaml・.claude/skills/anet-prepare-commit/agents/openai.yaml |
| anet-query-wiki | anet-query-wiki/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-query-wiki/SKILL.md・.claude/skills/anet-query-wiki/SKILL.md |
| anet-query-wiki | anet-query-wiki/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-query-wiki/agents/openai.yaml・.claude/skills/anet-query-wiki/agents/openai.yaml |
| anet-review | anet-review/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-review/SKILL.md・.claude/skills/anet-review/SKILL.md |
| anet-review | anet-review/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-review/agents/openai.yaml・.claude/skills/anet-review/agents/openai.yaml |
| anet-stats | anet-stats/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-stats/SKILL.md・.claude/skills/anet-stats/SKILL.md |
| anet-stats | anet-stats/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-stats/agents/openai.yaml・.claude/skills/anet-stats/agents/openai.yaml |
| anet-summary-page | anet-summary-page/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-summary-page/SKILL.md・.claude/skills/anet-summary-page/SKILL.md |
| anet-summary-page | anet-summary-page/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-summary-page/agents/openai.yaml・.claude/skills/anet-summary-page/agents/openai.yaml |
| anet-survey-queue | anet-survey-queue/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-survey-queue/SKILL.md・.claude/skills/anet-survey-queue/SKILL.md |
| anet-survey-queue | anet-survey-queue/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-survey-queue/agents/openai.yaml・.claude/skills/anet-survey-queue/agents/openai.yaml |
| anet-translate-docs | anet-translate-docs/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-translate-docs/SKILL.md・.claude/skills/anet-translate-docs/SKILL.md |
| anet-translate-docs | anet-translate-docs/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-translate-docs/agents/openai.yaml・.claude/skills/anet-translate-docs/agents/openai.yaml |
| anet-update-issue | anet-update-issue/SKILL.md | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-update-issue/SKILL.md・.claude/skills/anet-update-issue/SKILL.md |
| anet-update-issue | anet-update-issue/agents/openai.yaml | project | 一致 | 個人版に記録 | あり | .agents/skills/anet-update-issue/agents/openai.yaml・.claude/skills/anet-update-issue/agents/openai.yaml |
| grill-me | grill-me/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/grill-me/SKILL.md・.claude/skills/grill-me/SKILL.md |
| handoff | handoff/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/handoff/SKILL.md・.claude/skills/handoff/SKILL.md |
| improve-codebase-architecture | improve-codebase-architecture/DEEPENING.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/DEEPENING.md・.claude/skills/improve-codebase-architecture/DEEPENING.md |
| improve-codebase-architecture | improve-codebase-architecture/HTML-REPORT.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/HTML-REPORT.md・.claude/skills/improve-codebase-architecture/HTML-REPORT.md |
| improve-codebase-architecture | improve-codebase-architecture/INTERFACE-DESIGN.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/INTERFACE-DESIGN.md・.claude/skills/improve-codebase-architecture/INTERFACE-DESIGN.md |
| improve-codebase-architecture | improve-codebase-architecture/LANGUAGE.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/LANGUAGE.md・.claude/skills/improve-codebase-architecture/LANGUAGE.md |
| improve-codebase-architecture | improve-codebase-architecture/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/SKILL.md・.claude/skills/improve-codebase-architecture/SKILL.md |
| karpathy-guidelines | karpathy-guidelines/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/karpathy-guidelines/SKILL.md・.claude/skills/karpathy-guidelines/SKILL.md |
| tdd | tdd/SKILL.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/SKILL.md・.claude/skills/tdd/SKILL.md |
| tdd | tdd/deep-modules.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/deep-modules.md・.claude/skills/tdd/deep-modules.md |
| tdd | tdd/interface-design.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/interface-design.md・.claude/skills/tdd/interface-design.md |
| tdd | tdd/mocking.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/mocking.md・.claude/skills/tdd/mocking.md |
| tdd | tdd/refactoring.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/refactoring.md・.claude/skills/tdd/refactoring.md |
| tdd | tdd/tests.md | project | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/tests.md・.claude/skills/tdd/tests.md |

## 発見事項

### shadow

Claude 側は 4 本（うち中身違い 4 本）、Codex 側は 4 本（うち中身違い 4 本）。どの skill かは個人版に記録した。

### 実体コピーのドリフト

0 ファイル。`.agents/skills` と `.claude/skills` の 60 ファイルを中身で比べ、すべて一致した。

### 欠落

- 末尾の 2 章にテスト章が無い設計文書は 3 本。212_rnd_lifelong_novelty.jp.md は「9. 背景、実装と検証」、216_top_episode_memory.jp.md は「4. ログと検証」「5. 実装と検証の記録」で、検証の章はあるが章題が「テスト」でない。220_atari_env.jp.md は「6. ビルド統合」「7. 関連文書」で、テスト章が無い。testdata の README（rfd0082・rfd0099）は 6 章から引いている（docs/design の各文書の `##` 見出し）。
- テスト章の章題がゆれている。「テストと拡張時の確認事項」が 10 本、「テスト」が 3 本（011・115・230）、「テストと変更時の確認事項」が 1 本（160）。
- `src/core/base/testdata/rfd0215/README.md` は、前回に続き設計文書のテスト章から引かれていない。参照元は docs/memo/0215_muzero_audit_fixes_20impl.md の 52 行目と 120 行目だけで、120 行目は設計 110 への索引追加を見送ったと書く。MuZero 専用の設計文書は無く、MuZero に触れる 110 のテスト章にも載っていない。
- 契約（harness-map-contract.md の「workflow 図」）はレーンに CI を含む 6 本を定めるが、工程の図は 5 本。push は人間だけで、push の後の CI へ辺を引く工程がエージェント側に無い。人間のレビューから CI へ辺を引くと人間が CI を動かす図に見えるため、CI は俯瞰図と表 1 に置いた。契約と図の食い違いとして残す。
- docs/design/optuna.md は設計文書の名前の規則（`NNN_名前.jp.md`）の外にあり、表 1 の対象に入らない。030 と 140 の関連文書から引かれている。

### 死んだ動線

0 件。表 1 の全行に参照元がある。最も細いのは testdata の rfd0215 の README で、参照元は実装計画 1 本だけ。今回足した rfd0218 の README は、216 の「4. ログと検証」から引かれている。

### 機械化点

- 実体コピーの比較（`.agents/skills` と `.claude/skills` の中身の比較）を CI か hook で回せる。
- testdata の README が設計文書のテスト章から引かれているかを、追加のたびに検査できる（今回の rfd0215 のような取りこぼしを拾う）。
- 設計文書のテスト章の章題を 1 つに揃えれば、末尾 2 章の検査を章題の一致で機械化できる。
- CI のパス条件化と、改名の後の旧い名前の検索は前回からの候補のまま。

### evidence gap

- 根拠は HEAD 2b0d8f9d の追跡ファイルに置いた。作業ツリーの未コミットの変更（ほかの作業の差分）は反映していない。
- 参照元は、追跡ファイルにあるパス・ファイル名の文字列と、Markdown の相対リンクを解決した先から数えた。docs/agents（この地図自身）と、この地図を作る skill（anet-harness-map）からの名指しは参照元に数えない。HTML・画像・jsonl・csv・svg は数えない。今回は `git grep` の固定文字列で数えた。設計文書・Python tool・CI 定義はファイル名、それ以外は親フォルダ付きの末尾 2 要素（例: `quality/rfd.md`）、フォルダの行はフォルダのパスで引いた。前回と数え方が少し違うので、件数の増減は参照の増減と同じではない。ルートの README.md の行は、短いファイル名が他の README と区別できないため前回の値を引き継いだ。
- 参照元の件数は実際に読まれた回数を示さない。動的に組み立てる参照と、skill の起動の優先順位（shadow のときにどちらが選ばれるか）は確かめていない。
- RFD の改訂履歴行と docs/memo/README.md の「工程と担当」の照合はしていない。
