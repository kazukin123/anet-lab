# AI ハーネスの動線マップ

生成根拠は HEAD 2e792317557706bd61f5859f8f292222c25f4f4b。2026-12-30 の作業ツリーで、入口・各作業の条件・参照元と実体コピーを確認した。
先に表 2 で作業を選び、表 1 で該当ファイルを開く。図とカードは日本語で書いた。`meta.locale` を省き、固定の Viewer UI と `<html lang>` は英語になっている。

## 凡例と図の索引

用語の根拠は `.agents/skills/anet-harness-map/references/harness-map-contract.md` の「用語」。

| 語 | 意味 | 根拠 |
|---|---|---|
| AI ハーネス | エージェント（Claude Code / Codex）の振る舞いを決めるファイル群の総体。指示・規約・設計文書・RFD/ADR/用語集・検証資材・skill・memory・CI。コード本体は含まない | harness-map-contract.md「用語」の「AI ハーネス」 |
| 入口 | 条件なしに毎セッション読まれるファイル。`CLAUDE.md`、`AGENTS.md`、global の `CLAUDE.md`、memory の index | harness-map-contract.md「用語」の「入口」 |
| 条件読み | 作業の種類や領域で読むかどうかが決まる読み。入口以外の読みはすべてこれ | harness-map-contract.md「用語」の「条件読み」 |
| 動線 | 入口から末端（文書の章・skill・ツール）まで、エージェントがたどる参照の連なり。参照元の無い末端は「死んだ動線」 | harness-map-contract.md「用語」の「動線」 |
| shadow | 別スコープ（user-level）に同名の skill があり、project 版の代わりに起動しうる状態。Claude Code は `~/.claude/skills`、Codex は `~/.agents/skills` | harness-map-contract.md「用語」の「shadow」 |
| 実体コピー | 同じスコープ内で意図して同内容を 2 実体として置いている状態（`.agents/skills` と `.claude/skills`）。同期は手作業 | harness-map-contract.md「用語」の「実体コピー」 |

同じ名前でも、shadow は起動する版の確認が要る。実体コピーは両方に同じ内容があるのが正常で、確認するのは同期の有無である。

| 順序 | 図 | 何が分かるか | 表示 | ファイル |
|---|---|---|---|---|
| 1 | 俯瞰 | 入口 → 規約 → 領域の設計文書 → テスト章 → testdata README の順で読む文書と周りの skill・CI・ユーザー環境（AGENTS.md:45・602） | [表示](https://kazukin123.github.io/anet-lab/docs/agents/harness_map_architecture.html) | [HTML](harness_map_architecture.html) / [JSON](harness_map_architecture.archify.json) |
| 2 | 工程 | RFD の起票・再グリル・調整・実装・検証・レビュー・人間の確認と、定常整備・Run 分析・実験記録・ビルド（docs/memo/README.md「工程と担当」、表 2） | [表示](https://kazukin123.github.io/anet-lab/docs/agents/harness_map_workflow.html) | [HTML](harness_map_workflow.html) / [JSON](harness_map_workflow.archify.json) |

俯瞰図の入口の `CLAUDE.md → AGENTS.md` は Claude Code の読み順。Codex はリポジトリの `AGENTS.md` から読む（表 1、CLAUDE.md:4）。図のユーザー環境はこの入口と別の層で、個別の指示や同名の skill がある場合を示す（.agents/skills/anet-harness-map/SKILL.md:30–31）。

工程の図は人間・起票側・精査側・実装側・共通文書・CI を役割で分ける。起票と精査は別の枠にし、実装計画は実装する枠で作る。どのエージェントが各役割を持つかは固定しない。実装側の担当は「計画と実装」のカードで、編集前に読むものは表 2 で確認できる。6 レーンを保つとノード内の補足行は縮小時に小さくなるため、設定と 020 §3 の同時更新、条件読み、検証先を矢印とカードに分けた。

## 表 1 ノード在庫

根拠は読む条件か対象を確認できる箇所。参照元はそのファイルを指す文書などを 3 本まで挙げる。設計文書から検証資材へ進む場合は、最初に名前が出る行とテスト章の行が異なるので、根拠欄にテスト章を優先して載せた。

| 種別 | パス | 読む条件 | 誰が読む | 参照元 | 根拠 |
|---|---|---|---|---|---|
| 入口 | [CLAUDE.md](../../CLAUDE.md) | 常時 | Claude | AGENTS.md:23、.agents/skills/anet-housekeeping/SKILL.md:37、.claude/skills/anet-housekeeping/SKILL.md:37 ほか 11 ファイル | AGENTS.md:23 |
| 入口 | [AGENTS.md](../../AGENTS.md) | 常時 | 人間・Claude・Codex | CLAUDE.md:4、README.md:95、docs/design/040_development_environment.jp.md:295 ほか 306 ファイル | CLAUDE.md:4 |
| 規約・索引 | [README.md](../../README.md) | プロジェクトの概要と文書の置き場を引くとき（人間の入口） | 人間・Claude・Codex | docs/design/README.jp.md:87、docs/design/README.en.md:88、docs/wiki/index.md:3 ほか 65 ファイル | docs/design/README.jp.md:87 |
| 規約・索引 | [docs/agents/README.md](README.md) | 工程ごとの読む条件を引くとき | 人間・Claude・Codex | README.md:97、.agents/skills/anet-housekeeping/SKILL.md:37、.claude/skills/anet-housekeeping/SKILL.md:37 ほか 17 ファイル | README.md:97 |
| 設計文書 | [docs/design/010_framework_overview.jp.md](../design/010_framework_overview.jp.md) | 拡張点を基盤の外で書けるようにするとき・全体像を引くとき | 人間・Claude・Codex | AGENTS.md:354、docs/design/011_source_layout.jp.md:13、docs/design/100_runtime_and_configuration.jp.md:402 ほか 48 ファイル | docs/design/README.jp.md:25 |
| 設計文書 | [docs/design/011_source_layout.jp.md](../design/011_source_layout.jp.md) | ソース配置・公開ヘッダ・テストの置き場を変えるとき | 人間・Claude・Codex | docs/design/README.jp.md:37、docs/wiki/log.md:980、docs/management/issues/issue-20261212-5e57c9.md:16 ほか 10 ファイル | docs/design/README.jp.md:37 |
| 設計文書 | [docs/design/020_user_guide_run.jp.md](../design/020_user_guide_run.jp.md) | Runner を起動するとき・設定ファイルを書くとき | 人間・Claude・Codex | AGENTS.md:57、README.md:29、docs/design/010_framework_overview.jp.md:227 ほか 82 ファイル | docs/design/README.jp.md:45、AGENTS.md:57 |
| 設計文書 | [docs/design/030_user_guide_analysis.jp.md](../design/030_user_guide_analysis.jp.md) | Run を分析するとき | 人間・Claude・Codex | AGENTS.md:749、README.md:30、docs/design/010_framework_overview.jp.md:387 ほか 50 ファイル | docs/design/README.jp.md:46、AGENTS.md:749 |
| 設計文書 | [docs/design/040_development_environment.jp.md](../design/040_development_environment.jp.md) | ビルド・テストの環境を扱うとき・ビルドが詰まるとき | 人間・Claude・Codex | README.md:28、docs/design/010_framework_overview.jp.md:40、docs/design/020_user_guide_run.jp.md:31 ほか 19 ファイル | docs/design/README.jp.md:52 |
| 設計文書 | [docs/design/100_runtime_and_configuration.jp.md](../design/100_runtime_and_configuration.jp.md) | 設定の解決順や Run の組み立てを変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:227、docs/design/020_user_guide_run.jp.md:111、docs/design/110_agents_and_learning.jp.md:31 ほか 72 ファイル | docs/design/README.jp.md:60 |
| 設計文書 | [docs/design/110_agents_and_learning.jp.md](../design/110_agents_and_learning.jp.md) | Agent・Actor・Learner の契約や所有権を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:233、docs/design/020_user_guide_run.jp.md:691、docs/design/100_runtime_and_configuration.jp.md:94 ほか 65 ファイル | docs/design/README.jp.md:61 |
| 設計文書 | [docs/design/115_on_policy_learning.jp.md](../design/115_on_policy_learning.jp.md) | 方策の分布や advantage、Head の合成を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:245、docs/design/110_agents_and_learning.jp.md:21、docs/design/130_neural_networks.jp.md:69 ほか 25 ファイル | docs/design/README.jp.md:62 |
| 設計文書 | [docs/design/120_environments.jp.md](../design/120_environments.jp.md) | 環境を追加し、BatchEnv や Reset・Step を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:170、docs/design/020_user_guide_run.jp.md:62、docs/design/100_runtime_and_configuration.jp.md:405 ほか 65 ファイル | docs/design/README.jp.md:63 |
| 設計文書 | [docs/design/130_neural_networks.jp.md](../design/130_neural_networks.jp.md) | Body・Head の組み立て、forward や公開出力を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:165、docs/design/110_agents_and_learning.jp.md:21、docs/design/115_on_policy_learning.jp.md:18 ほか 89 ファイル | docs/design/README.jp.md:64 |
| 設計文書 | [docs/design/135_forwarder_and_perception.jp.md](../design/135_forwarder_and_perception.jp.md) | 観測の spec、履歴の取り出しや Perception を変えるとき | 人間・Claude・Codex | docs/design/020_user_guide_run.jp.md:335、docs/design/110_agents_and_learning.jp.md:67、docs/design/130_neural_networks.jp.md:41 ほか 51 ファイル | docs/design/README.jp.md:65 |
| 設計文書 | [docs/design/140_observability.jp.md](../design/140_observability.jp.md) | 通知・記録の時点、Trace の値、指標の欠測条件を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:89、docs/design/020_user_guide_run.jp.md:693、docs/design/030_user_guide_analysis.jp.md:555 ほか 121 ファイル | docs/design/README.jp.md:66 |
| 設計文書 | [docs/design/150_replay_buffer.jp.md](../design/150_replay_buffer.jp.md) | Replay の保存・抽選・転送・割引収益を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:253、docs/design/020_user_guide_run.jp.md:694、docs/design/100_runtime_and_configuration.jp.md:407 ほか 82 ファイル | docs/design/README.jp.md:67 |
| 設計文書 | [docs/design/155_lane_time_tensor_store.jp.md](../design/155_lane_time_tensor_store.jp.md) | lane ごとの系列の保存範囲を変えるとき | 人間・Claude・Codex | docs/design/135_forwarder_and_perception.jp.md:51、docs/design/150_replay_buffer.jp.md:70、docs/design/README.jp.md:68 ほか 11 ファイル | docs/design/README.jp.md:68 |
| 設計文書 | [docs/design/160_applications_and_tools.jp.md](../design/160_applications_and_tools.jp.md) | Runner の画面、Viewer との連携、補助ツールを変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:363、docs/design/020_user_guide_run.jp.md:466、docs/design/030_user_guide_analysis.jp.md:556 ほか 91 ファイル | docs/design/README.jp.md:69 |
| 設計文書 | [docs/design/200_dqn_agents.jp.md](../design/200_dqn_agents.jp.md) | DefaultDQN・Rainbow の学習・同期、状態価値 V を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:245、docs/design/020_user_guide_run.jp.md:412、docs/design/030_user_guide_analysis.jp.md:242 ほか 160 ファイル | docs/design/README.jp.md:77 |
| 設計文書 | [docs/design/210_metrics_viewer.jp.md](../design/210_metrics_viewer.jp.md) | Viewer の取り込み、キャッシュ、表示設定を変えるとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:20、docs/design/README.jp.md:78、docs/wiki/log.md:88 ほか 47 ファイル | docs/design/README.jp.md:78 |
| 設計文書 | [docs/design/212_rnd_lifelong_novelty.jp.md](../design/212_rnd_lifelong_novelty.jp.md) | RND の採点・内的報酬・補助学習を変えるとき | 人間・Claude・Codex | docs/design/140_observability.jp.md:225、docs/design/150_replay_buffer.jp.md:118、docs/design/200_dqn_agents.jp.md:48 ほか 69 ファイル | docs/design/README.jp.md:79 |
| 設計文書 | [docs/design/214_value_decomposition.jp.md](../design/214_value_decomposition.jp.md) | 外的・内的 Q の結合、学習目標や診断を変えるとき | 人間・Claude・Codex | docs/design/020_user_guide_run.jp.md:104、docs/design/140_observability.jp.md:338、docs/design/200_dqn_agents.jp.md:927 ほか 41 ファイル | docs/design/README.jp.md:80 |
| 設計文書 | [docs/design/216_top_episode_memory.jp.md](../design/216_top_episode_memory.jp.md) | 上位エピソード記憶の採否、混合 Replay や損失を変えるとき | 人間・Claude・Codex | docs/design/135_forwarder_and_perception.jp.md:180、docs/design/150_replay_buffer.jp.md:412、docs/design/200_dqn_agents.jp.md:653 ほか 30 ファイル | docs/design/README.jp.md:81 |
| 設計文書 | [docs/design/220_atari_env.jp.md](../design/220_atari_env.jp.md) | Atari の前処理、ALE 設定や表示を変えるとき | 人間・Claude・Codex | docs/design/040_development_environment.jp.md:190、docs/design/README.jp.md:82、docs/wiki/log.md:89 ほか 49 ファイル | docs/design/README.jp.md:82 |
| 設計文書 | [docs/design/230_ppo_agents.jp.md](../design/230_ppo_agents.jp.md) | PPO の rollout、更新やネットワーク共有を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:245、docs/design/110_agents_and_learning.jp.md:21、docs/design/115_on_policy_learning.jp.md:18 ほか 33 ファイル | docs/design/README.jp.md:83 |
| 設計文書 | [docs/design/README.jp.md](../design/README.jp.md) | 設計文書の索引を引くとき | 人間・Claude・Codex | README.md:37、docs/design/010_framework_overview.jp.md:417、docs/wiki/log.md:90 ほか 10 ファイル | README.md:37 |
| 用語集 | [CONTEXT.md](../../CONTEXT.md) | 新しい名前を付けるとき・別の語で呼びたくなったとき | 人間・Claude・Codex | AGENTS.md:524、README.md:51、docs/design/010_framework_overview.jp.md:421 ほか 359 ファイル | AGENTS.md:524 |
| 規約・索引 | [docs/ownership_guideline.md](../ownership_guideline.md) | Agent 実装の所有権を変えるとき | 人間・Claude・Codex | docs/design/010_framework_overview.jp.md:422、docs/design/110_agents_and_learning.jp.md:79、docs/design/200_dqn_agents.jp.md:989 ほか 16 ファイル | docs/design/010_framework_overview.jp.md:422 |
| 規約・索引 | [docs/memo/README.md](../memo/README.md) | RFD の採番・工程と担当・リンク規約を引くとき | 人間・Claude・Codex | README.md:59、docs/design/160_applications_and_tools.jp.md:448、.agents/skills/anet-create-rfd/SKILL.md:125 ほか 51 ファイル | README.md:59 |
| 規約・索引 | [docs/experiments/README.md](../experiments/README.md) | 実験記録を書く・読むとき | 人間・Claude・Codex | README.md:66、docs/wiki/log.md:202、docs/wiki/concepts/measurement/evaluation.md:75 ほか 6 ファイル | README.md:66 |
| 規約・索引 | [reports/INDEX.md](../../reports/INDEX.md) | 調査のキューを回すとき・RFD の問いで事例を確かめるとき | 人間・Claude・Codex | README.md:68、.agents/skills/README.md:20、.agents/skills/anet-create-rfd/SKILL.md:157 ほか 36 ファイル | README.md:68 |
| レビュー観点 | [docs/quality/impl.md](../quality/impl.md) | AGENTS.md「作業ごとに読むもの」の行に当たるとき | 人間・Claude・Codex | AGENTS.md:49、docs/design/010_framework_overview.jp.md:369、docs/design/020_user_guide_run.jp.md:179 ほか 127 ファイル | AGENTS.md:49 |
| レビュー観点 | [docs/quality/rfd.md](../quality/rfd.md) | RFD を書く・直すとき | 人間・Claude・Codex | AGENTS.md:52、.agents/skills/anet-create-rfd/SKILL.md:8、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:194 ほか 35 ファイル | AGENTS.md:52 |
| レビュー観点 | [docs/quality/refactor.md](../quality/refactor.md) | リファクタリングの監査のとき | 人間・Claude・Codex | .agents/skills/anet-audit/SKILL.md:18、docs/process/registry.md:23、docs/wiki/README.md:84 ほか 70 ファイル | .agents/skills/anet-audit/SKILL.md:18 |
| プロセス契約 | [docs/process/numbering.md](../process/numbering.md) | 課題などの ID を採番するとき | 人間・Claude・Codex | .agents/skills/anet-create-issue/SKILL.md:21、.claude/skills/anet-create-issue/SKILL.md:21、docs/management/issues/README.md:11 ほか 3 ファイル | .agents/skills/anet-create-issue/SKILL.md:21 |
| プロセス契約 | [docs/process/protocol.md](../process/protocol.md) | レビューを依頼する・課題の候補を挙げるとき | 人間・Claude・Codex | .agents/skills/anet-create-issue/SKILL.md:237、.agents/skills/anet-create-rfd/SKILL.md:8、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:202 ほか 34 ファイル | .agents/skills/anet-create-issue/SKILL.md:237 |
| プロセス契約 | [docs/process/registry.md](../process/registry.md) | 成果物ごとの観点を引くとき・プロセス契約とレビューエージェントの定義を直すとき | 人間・Claude・Codex | AGENTS.md:54、.agents/skills/anet-create-issue/SKILL.md:15、.agents/skills/anet-create-rfd/SKILL.md:8 ほか 36 ファイル | AGENTS.md:54 |
| プロセス契約 | [docs/process/summary-page/README.md](../process/summary-page/README.md) | 会話のまとめページを作る・更新するとき | 人間・Claude・Codex | AGENTS.md:106、.agents/skills/anet-summary-page/SKILL.md:8、.claude/skills/anet-summary-page/SKILL.md:8 ほか 7 ファイル | AGENTS.md:106 |
| プロセス契約 | [docs/process/summary-page/grill.md](../process/summary-page/grill.md) | グリルの会話のまとめページを作るとき | 人間・Claude・Codex | docs/management/issues/issue-20261122-717309.md:59、docs/process/summary-page/README.md:9、docs/wiki/concepts/framework/311_dev_tools.md:440 ほか 1 ファイル | docs/process/summary-page/README.md:9 |
| プロセス契約 | [docs/process/summary-page/exp.md](../process/summary-page/exp.md) | 実験の会話のまとめページを作るとき | 人間・Claude・Codex | docs/process/summary-page/README.md:10、docs/wiki/concepts/framework/311_dev_tools.md:438 | docs/process/summary-page/README.md:10 |
| プロセス契約 | [docs/process/summary-page/general.md](../process/summary-page/general.md) | ほかの場面のまとめページを作るとき | 人間・Claude・Codex | docs/process/summary-page/README.md:11、docs/wiki/concepts/framework/311_dev_tools.md:439 | docs/process/summary-page/README.md:11 |
| wiki | [docs/wiki/README.md](../wiki/README.md) | wiki を書く・直すとき | 人間・Claude・Codex | AGENTS.md:512、docs/design/160_applications_and_tools.jp.md:445、.agents/skills/anet-create-rfd/SKILL.md:157 ほか 45 ファイル | AGENTS.md:512 |
| wiki | [docs/wiki/index.md](../wiki/index.md) | RFD を起こす前・Run 分析の結論の前・構造を変える前 | 人間・Claude・Codex | AGENTS.md:507、README.md:40、.agents/skills/anet-create-rfd/SKILL.md:18 ほか 85 ファイル | AGENTS.md:507 |
| エージェント定義 | [.claude/agents/anet-other-model.md](../../.claude/agents/anet-other-model.md) | 別モデルの検討を頼むとき | Claude | .agents/skills/anet-create-rfd/SKILL.md:282、.claude/skills/anet-create-rfd/SKILL.md:282、docs/wiki/concepts/framework/311_dev_tools.md:394 ほか 2 ファイル | .agents/skills/anet-create-rfd/SKILL.md:282 |
| エージェント定義 | [.claude/agents/anet-review-agent.md](../../.claude/agents/anet-review-agent.md) | レビューを頼むとき | Claude・Codex | .agents/skills/anet-improve/SKILL.md:61、.codex/agents/anet-review-agent.toml:5、docs/process/registry.md:33 ほか 7 ファイル | .agents/skills/anet-improve/SKILL.md:61 |
| エージェント定義 | [.codex/agents/anet-review-agent.toml](../../.codex/agents/anet-review-agent.toml) | レビューを頼むとき | Codex | docs/process/registry.md:33、docs/management/issues/issue-20261123-2cda10.md:19、docs/wiki/concepts/framework/311_dev_tools.md:397 ほか 1 ファイル | docs/process/registry.md:33 |
| hook | [.agents/hooks/commit_cue.py](../../.agents/hooks/commit_cue.py) | エージェントの実行時に自動で効く（読む文書ではない） | Claude・Codex（hook から） | AGENTS.md:317、docs/design/160_applications_and_tools.jp.md:452、docs/design/160_applications_and_tools.en.md:453 ほか 8 ファイル | AGENTS.md:317 |
| hook | [.agents/hooks/search_guard.py](../../.agents/hooks/search_guard.py) | エージェントの実行時に自動で効く（読む文書ではない） | Claude・Codex（hook から） | AGENTS.md:162、docs/design/160_applications_and_tools.jp.md:453、docs/design/160_applications_and_tools.en.md:466 ほか 8 ファイル | AGENTS.md:162 |
| hook | [.codex/hooks.json](../../.codex/hooks.json) | エージェントの実行時に自動で効く（読む文書ではない） | Codex | docs/design/160_applications_and_tools.jp.md:452、docs/design/160_applications_and_tools.en.md:454、.agents/hooks/commit_cue.py:6 ほか 5 ファイル | docs/design/160_applications_and_tools.jp.md:452 |
| hook | [.claude/settings.json](../../.claude/settings.json) | エージェントの実行時に自動で効く（読む文書ではない） | Claude | docs/design/160_applications_and_tools.jp.md:452、docs/design/160_applications_and_tools.en.md:454、.agents/hooks/commit_cue.py:5 ほか 5 ファイル | docs/design/160_applications_and_tools.jp.md:452 |
| hook（ひな型） | [.agents/user-hooks/README.md](../../.agents/user-hooks/README.md) | ユーザー単位の hook を新しい PC に入れるとき・直したとき（置いてあるだけでは動かない） | 人間・Claude | docs/wiki/concepts/framework/311_dev_tools.md:391 | .agents/user-hooks/README.md:3・5 |
| 検証資材 | [src/core/base/testdata/rfd0061/README.md](../../src/core/base/testdata/rfd0061/README.md) | 設計 110 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/110_agents_and_learning.jp.md:253、docs/design/110_agents_and_learning.en.md:254、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:237 | docs/design/110_agents_and_learning.jp.md:253 |
| 検証資材 | [src/core/base/testdata/rfd0072/README.md](../../src/core/base/testdata/rfd0072/README.md) | 設計 100・135 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.jp.md:396、docs/design/135_forwarder_and_perception.jp.md:198、docs/design/100_runtime_and_configuration.en.md:396 ほか 12 ファイル | docs/design/100_runtime_and_configuration.jp.md:396 |
| 検証資材 | [src/core/base/testdata/rfd0078/README.md](../../src/core/base/testdata/rfd0078/README.md) | 設計 150 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:406、docs/design/150_replay_buffer.en.md:409 | docs/design/150_replay_buffer.jp.md:406 |
| 検証資材 | [src/core/base/testdata/rfd0082/README.md](../../src/core/base/testdata/rfd0082/README.md) | 設計 220 の「6. ビルド統合」から検証に進むとき | 人間・Claude・Codex | docs/design/220_atari_env.jp.md:390、docs/design/220_atari_env.en.md:391、docs/management/issues/issue-20261225-eedfe8.md:57 ほか 1 ファイル | docs/design/220_atari_env.jp.md:390 |
| 検証資材 | [src/core/base/testdata/rfd0084/README.md](../../src/core/base/testdata/rfd0084/README.md) | 設計 130 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/130_neural_networks.jp.md:448、docs/design/200_dqn_agents.jp.md:697、docs/design/130_neural_networks.en.md:449 ほか 5 ファイル | docs/design/130_neural_networks.jp.md:448 |
| 検証資材 | [src/core/base/testdata/rfd0089/README.md](../../src/core/base/testdata/rfd0089/README.md) | 設計 210 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/210_metrics_viewer.jp.md:1160、docs/design/210_metrics_viewer.en.md:1162、docs/memo/0196_metrics_viewer_run_comparison_10rfd.md:385 ほか 1 ファイル | docs/design/210_metrics_viewer.jp.md:1160 |
| 検証資材 | [src/core/base/testdata/rfd0090/README.md](../../src/core/base/testdata/rfd0090/README.md) | 設計 210 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/210_metrics_viewer.jp.md:1159、docs/design/210_metrics_viewer.en.md:1161、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:299 | docs/design/210_metrics_viewer.jp.md:1159 |
| 検証資材 | [src/core/base/testdata/rfd0092/README.md](../../src/core/base/testdata/rfd0092/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/200_dqn_agents.jp.md:974、docs/design/200_dqn_agents.en.md:1004、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:243 ほか 3 ファイル | docs/design/200_dqn_agents.jp.md:974 |
| 検証資材 | [src/core/base/testdata/rfd0093/README.md](../../src/core/base/testdata/rfd0093/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/200_dqn_agents.jp.md:923、docs/design/200_dqn_agents.en.md:927、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:301 ほか 1 ファイル | docs/design/200_dqn_agents.jp.md:976 |
| 検証資材 | [src/core/base/testdata/rfd0094/README.md](../../src/core/base/testdata/rfd0094/README.md) | 設計 100・140・160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.jp.md:181、docs/design/140_observability.jp.md:404、docs/design/160_applications_and_tools.jp.md:158 ほか 4 ファイル | docs/design/100_runtime_and_configuration.jp.md:387 |
| 検証資材 | [src/core/base/testdata/rfd0095/README.md](../../src/core/base/testdata/rfd0095/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:471、docs/design/160_applications_and_tools.en.md:472、docs/memo/0112_claude_memory_tidy_10rfd.md:329 ほか 1 ファイル | docs/design/160_applications_and_tools.jp.md:471 |
| 検証資材 | [src/core/base/testdata/rfd0097/README.md](../../src/core/base/testdata/rfd0097/README.md) | 設計 120・135 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/120_environments.jp.md:289、docs/design/135_forwarder_and_perception.jp.md:198、docs/design/220_atari_env.jp.md:400 ほか 4 ファイル | docs/design/120_environments.jp.md:289 |
| 検証資材 | [src/core/base/testdata/rfd0098/README.md](../../src/core/base/testdata/rfd0098/README.md) | 設計 150・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/140_observability.jp.md:426、docs/design/150_replay_buffer.jp.md:389、docs/design/200_dqn_agents.jp.md:959 ほか 13 ファイル | docs/design/150_replay_buffer.jp.md:389 |
| 検証資材 | [src/core/base/testdata/rfd0099/README.md](../../src/core/base/testdata/rfd0099/README.md) | 設計 220 の「6. ビルド統合」から検証に進むとき | 人間・Claude・Codex | docs/design/220_atari_env.jp.md:388、docs/design/220_atari_env.en.md:389、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:251 | docs/design/220_atari_env.jp.md:388 |
| 検証資材 | [src/core/base/testdata/rfd0100/README.md](../../src/core/base/testdata/rfd0100/README.md) | 設計 120 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/120_environments.jp.md:291、docs/design/120_environments.en.md:302、docs/memo/done/0102_gridmaze_seed_mode_10rfd.md:112 | docs/design/120_environments.jp.md:291 |
| 検証資材 | [src/core/base/testdata/rfd0101/README.md](../../src/core/base/testdata/rfd0101/README.md) | 設計 150・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:387、docs/design/200_dqn_agents.jp.md:957、docs/design/150_replay_buffer.en.md:390 ほか 1 ファイル | docs/design/150_replay_buffer.jp.md:387 |
| 検証資材 | [src/core/base/testdata/rfd0102/README.md](../../src/core/base/testdata/rfd0102/README.md) | 設計 120 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/120_environments.jp.md:303、docs/design/120_environments.en.md:304、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:253 | docs/design/120_environments.jp.md:303 |
| 検証資材 | [src/core/base/testdata/rfd0103/README.md](../../src/core/base/testdata/rfd0103/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/140_observability.jp.md:424、docs/design/200_dqn_agents.jp.md:600、docs/design/140_observability.en.md:427 ほか 14 ファイル | docs/design/200_dqn_agents.jp.md:955 |
| 検証資材 | [src/core/base/testdata/rfd0104/README.md](../../src/core/base/testdata/rfd0104/README.md) | 設計 150・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/110_agents_and_learning.jp.md:191、docs/design/140_observability.jp.md:416、docs/design/150_replay_buffer.jp.md:225 ほか 7 ファイル | docs/design/150_replay_buffer.jp.md:385 |
| 検証資材 | [src/core/base/testdata/rfd0105/README.md](../../src/core/base/testdata/rfd0105/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:158、docs/design/160_applications_and_tools.en.md:160、docs/memo/0122_small_refactor_and_test_gap_fixes_10rfd.md:366 ほか 2 ファイル | docs/design/160_applications_and_tools.jp.md:469 |
| 検証資材 | [src/core/base/testdata/rfd0106/README.md](../../src/core/base/testdata/rfd0106/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/200_dqn_agents.jp.md:951、docs/design/200_dqn_agents.en.md:955、docs/experiments/default-dqn/atari/2026-10-29_temporl-skip-forward-stage0.md:294 | docs/design/200_dqn_agents.jp.md:951 |
| 検証資材 | [src/core/base/testdata/rfd0109/README.md](../../src/core/base/testdata/rfd0109/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:467、docs/design/160_applications_and_tools.en.md:480、src/core/base/testdata/rfd0122/README.md:12 ほか 3 ファイル | docs/design/160_applications_and_tools.jp.md:467 |
| 検証資材 | [src/core/base/testdata/rfd0110/README.md](../../src/core/base/testdata/rfd0110/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:465、docs/design/160_applications_and_tools.en.md:478、docs/memo/0195_document_term_rfd_and_4digit_numbers_20impl.md:259 ほか 2 ファイル | docs/design/160_applications_and_tools.jp.md:465 |
| 検証資材 | [src/core/base/testdata/rfd0111/README.md](../../src/core/base/testdata/rfd0111/README.md) | 設計 210 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/210_metrics_viewer.jp.md:1137、docs/design/210_metrics_viewer.en.md:1139 | docs/design/210_metrics_viewer.jp.md:1137 |
| 検証資材 | [src/core/base/testdata/rfd0114/README.md](../../src/core/base/testdata/rfd0114/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:463、docs/design/160_applications_and_tools.en.md:464、src/core/base/testdata/rfd0095/README.md:5 ほか 1 ファイル | docs/design/160_applications_and_tools.jp.md:463 |
| 検証資材 | [src/core/base/testdata/rfd0115/README.md](../../src/core/base/testdata/rfd0115/README.md) | 設計 120・140 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/120_environments.jp.md:277、docs/design/140_observability.jp.md:514、docs/design/120_environments.en.md:278 ほか 3 ファイル | docs/design/120_environments.jp.md:277 |
| 検証資材 | [src/core/base/testdata/rfd0116/README.md](../../src/core/base/testdata/rfd0116/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/200_dqn_agents.jp.md:949、docs/design/212_rnd_lifelong_novelty.jp.md:392、docs/design/200_dqn_agents.en.md:953 ほか 7 ファイル | docs/design/200_dqn_agents.jp.md:949 |
| 検証資材 | [src/core/base/testdata/rfd0117/README.md](../../src/core/base/testdata/rfd0117/README.md) | 設計 100・130 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.jp.md:384、docs/design/130_neural_networks.jp.md:434、docs/design/100_runtime_and_configuration.en.md:384 ほか 8 ファイル | docs/design/100_runtime_and_configuration.jp.md:384 |
| 検証資材 | [src/core/base/testdata/rfd0121/README.md](../../src/core/base/testdata/rfd0121/README.md) | 設計 150・200・214 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:382、docs/design/200_dqn_agents.jp.md:943、docs/design/212_rnd_lifelong_novelty.jp.md:386 ほか 8 ファイル | docs/design/150_replay_buffer.jp.md:382 |
| 検証資材 | [src/core/base/testdata/rfd0122/README.md](../../src/core/base/testdata/rfd0122/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:461、docs/design/160_applications_and_tools.en.md:462、docs/memo/0125_dqn_learner_update_skeleton_10rfd.md:117 ほか 1 ファイル | docs/design/160_applications_and_tools.jp.md:461 |
| 検証資材 | [src/core/base/testdata/rfd0123/README.md](../../src/core/base/testdata/rfd0123/README.md) | 設計 212 の「9. 背景、実装と検証」から検証に進むとき | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.jp.md:390、docs/design/212_rnd_lifelong_novelty.en.md:391、docs/memo/0127_eval_trace_intrinsic_reward_columns_10rfd.md:519 ほか 1 ファイル | docs/design/212_rnd_lifelong_novelty.jp.md:390 |
| 検証資材 | [src/core/base/testdata/rfd0125/README.md](../../src/core/base/testdata/rfd0125/README.md) | 設計 200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/200_dqn_agents.jp.md:947、docs/design/200_dqn_agents.en.md:976、docs/management/issues/issue-20261103-ab98b7.md:67 ほか 1 ファイル | docs/design/200_dqn_agents.jp.md:947 |
| 検証資材 | [src/core/base/testdata/rfd0127/README.md](../../src/core/base/testdata/rfd0127/README.md) | 設計 140 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/140_observability.jp.md:512、docs/design/212_rnd_lifelong_novelty.jp.md:431、docs/design/140_observability.en.md:530 ほか 4 ファイル | docs/design/140_observability.jp.md:512 |
| 検証資材 | [src/core/base/testdata/rfd0128/README.md](../../src/core/base/testdata/rfd0128/README.md) | 設計 150・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:384、docs/design/200_dqn_agents.jp.md:945、docs/design/212_rnd_lifelong_novelty.jp.md:388 ほか 10 ファイル | docs/design/150_replay_buffer.jp.md:384 |
| 検証資材 | [src/core/base/testdata/rfd0130/README.md](../../src/core/base/testdata/rfd0130/README.md) | 設計 212 の「9. 背景、実装と検証」から検証に進むとき | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.jp.md:384、docs/design/212_rnd_lifelong_novelty.en.md:385、docs/memo/0191_rnd_raw_error_and_recent_learning_10rfd.md:820 ほか 2 ファイル | docs/design/212_rnd_lifelong_novelty.jp.md:384 |
| 検証資材 | [src/core/base/testdata/rfd0158/README.md](../../src/core/base/testdata/rfd0158/README.md) | 設計 140 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/140_observability.jp.md:531、docs/design/140_observability.en.md:549、docs/memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md:69 | docs/design/140_observability.jp.md:531 |
| 検証資材 | [src/core/base/testdata/rfd0170/README.md](../../src/core/base/testdata/rfd0170/README.md) | 設計 130・140 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/130_neural_networks.jp.md:452、docs/design/140_observability.jp.md:516、docs/design/130_neural_networks.en.md:453 ほか 2 ファイル | docs/design/130_neural_networks.jp.md:452 |
| 検証資材 | [src/core/base/testdata/rfd0182/README.md](../../src/core/base/testdata/rfd0182/README.md) | 設計 011・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/011_source_layout.jp.md:44、docs/design/200_dqn_agents.jp.md:941、docs/design/011_source_layout.en.md:45 ほか 2 ファイル | docs/design/011_source_layout.jp.md:44 |
| 検証資材 | [src/core/base/testdata/rfd0191/README.md](../../src/core/base/testdata/rfd0191/README.md) | 設計 212 の「9. 背景、実装と検証」から検証に進むとき | 人間・Claude・Codex | docs/design/212_rnd_lifelong_novelty.jp.md:382、docs/design/212_rnd_lifelong_novelty.en.md:383、docs/memo/0191_rnd_raw_error_and_recent_learning_20impl.md:37 ほか 2 ファイル | docs/design/212_rnd_lifelong_novelty.jp.md:382 |
| 検証資材 | [src/core/base/testdata/rfd0194/README.md](../../src/core/base/testdata/rfd0194/README.md) | 設計 100 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/100_runtime_and_configuration.jp.md:385、docs/design/100_runtime_and_configuration.en.md:385、docs/management/issues/issue-20261225-09fc48.md:72 ほか 4 ファイル | docs/design/100_runtime_and_configuration.jp.md:385 |
| 検証資材 | [src/core/base/testdata/rfd0201/README.md](../../src/core/base/testdata/rfd0201/README.md) | 設計 216 の「5. 実装と検証の記録」から検証に進むとき | 人間・Claude・Codex | docs/design/216_top_episode_memory.jp.md:154、docs/design/216_top_episode_memory.en.md:155、docs/memo/0201_top_episode_memory_sil_lower_bound_20impl.md:49 | docs/design/216_top_episode_memory.jp.md:154 |
| 検証資材 | [src/core/base/testdata/rfd0202/README.md](../../src/core/base/testdata/rfd0202/README.md) | 設計 160 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:472、docs/design/160_applications_and_tools.en.md:485、docs/memo/0203_wiki_page_yaml_header_10rfd.md:316 ほか 2 ファイル | docs/design/160_applications_and_tools.jp.md:472 |
| 検証資材 | [src/core/base/testdata/rfd0211/README.md](../../src/core/base/testdata/rfd0211/README.md) | 設計 120・130・200 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/120_environments.jp.md:273、docs/design/130_neural_networks.jp.md:430、docs/design/200_dqn_agents.jp.md:939 ほか 5 ファイル | docs/design/120_environments.jp.md:273 |
| 検証資材 | [src/core/base/testdata/rfd0215/README.md](../../src/core/base/testdata/rfd0215/README.md) | MuZero の行動・勾配・更新を変更の前後で比べるとき。設計文書からは引かれていない | 人間・Claude・Codex | docs/memo/0215_muzero_audit_fixes_20impl.md:52 | docs/memo/0215_muzero_audit_fixes_20impl.md:52 |
| 検証資材 | [src/core/base/testdata/rfd0218/README.md](../../src/core/base/testdata/rfd0218/README.md) | 設計 216 の「5. 実装と検証の記録」から検証に進むとき | 人間・Claude・Codex | docs/design/216_top_episode_memory.jp.md:112、docs/design/216_top_episode_memory.en.md:113、docs/memo/0218_top_episode_shorter_on_tie_20impl.md:56 | docs/design/216_top_episode_memory.jp.md:112 |
| 検証資材 | [src/core/base/testdata/rfd0221/README.md](../../src/core/base/testdata/rfd0221/README.md) | 設計 220 の「6. ビルド統合」から検証に進むとき | 人間・Claude・Codex | docs/design/220_atari_env.jp.md:386、docs/design/220_atari_env.en.md:387、docs/memo/0221_atari_life_loss_penalty_20impl.md:43 | docs/design/220_atari_env.jp.md:386 |
| 検証資材 | [src/core/base/testdata/rfd0228/README.md](../../src/core/base/testdata/rfd0228/README.md) | 設計 150 のテスト章から該当の検証へ進むとき | 人間・Claude・Codex | docs/design/150_replay_buffer.jp.md:380、docs/design/150_replay_buffer.en.md:383、docs/memo/0228_batched_row_writes_for_many_observation_keys_20impl.md:43 | docs/design/150_replay_buffer.jp.md:380 |
| CI | [.github/workflows/gemini_ai_review.yml](../../.github/workflows/gemini_ai_review.yml) | AI レビューの起動条件を確かめるとき | 人間・Claude・Codex | docs/wiki/concepts/framework/311_dev_tools.md:401、docs/memo/0156_cicd_improvement_10rfd.md:7 | .github/workflows/gemini_ai_review.yml:3–6 |
| CI | [.github/workflows/pages.yml](../../.github/workflows/pages.yml) | main の docs 以下と Pages 定義の変更、公開条件を調べるとき | 人間・Claude・Codex | .agents/skills/anet-translate-docs/SKILL.md:8、.claude/skills/anet-translate-docs/SKILL.md:8、docs/wiki/concepts/framework/311_dev_tools.md:402 ほか 4 ファイル | .github/workflows/pages.yml:10–16 |
| CI | [.github/workflows/release.yml](../../.github/workflows/release.yml) | v で始まるタグと手動実行の処理を確認するとき | 人間・Claude・Codex | docs/adr/0017-release-zip-mirrors-repo-layout.md:16、docs/management/issues/issue-20261103-554849.md:41、docs/management/issues/issue-20261103-b13ed2.md:33 ほか 11 ファイル | .github/workflows/release.yml:3–11、290–312 |
| CI | [.github/workflows/windows-ci.yml](../../.github/workflows/windows-ci.yml) | Windows のビルドとテストを調べるとき | 人間・Claude・Codex | README.md:3、docs/design/040_development_environment.jp.md:45、docs/design/040_development_environment.en.md:46 ほか 8 ファイル | .github/workflows/windows-ci.yml:3–6 |
| Python tool | [apps/tools/atari5.py](../../apps/tools/atari5.py) | Atari-5 を 1 つのベンチマークとして読むとき | 人間・Claude・Codex | AGENTS.md:774、reports/survey/few_seed_comparison_reporting_survey_2026-11-04.md:203、docs/management/issues/issue-20261225-1f5c99.md:7 ほか 8 ファイル | AGENTS.md:774 |
| Python tool | [apps/tools/compress_workspace_metrics_test.py](../../apps/tools/compress_workspace_metrics_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:592、docs/wiki/concepts/framework/311_dev_tools.md:411 | AGENTS.md:592 |
| Python tool | [apps/tools/inspect_run.py](../../apps/tools/inspect_run.py) | Run を分析するとき | 人間・Claude・Codex | AGENTS.md:739、docs/design/030_user_guide_analysis.jp.md:372、docs/design/140_observability.jp.md:376 ほか 71 ファイル | AGENTS.md:752 |
| Python tool | [apps/tools/inspect_run_test.py](../../apps/tools/inspect_run_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:595、docs/wiki/concepts/framework/311_dev_tools.md:413、src/core/base/testdata/rfd0089/README.md:24 ほか 22 ファイル | AGENTS.md:595 |
| Python tool | [apps/tools/metrics_source_test.py](../../apps/tools/metrics_source_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:594、docs/wiki/concepts/framework/311_dev_tools.md:414、docs/memo/0214_core_tools_viewer_audit_fixes_10rfd.md:323 ほか 2 ファイル | AGENTS.md:594 |
| Python tool | [apps/tools/mlflow_bridge.py](../../apps/tools/mlflow_bridge.py) | Run フォルダ名の規約を変えるとき | 人間・Claude・Codex | AGENTS.md:688、apps/tools/resolve_workspace_test.ps1:137、docs/management/issues/issue-20261225-467068.md:7 ほか 6 ファイル | AGENTS.md:688 |
| Python tool | [apps/tools/mlflow_bridge_test.py](../../apps/tools/mlflow_bridge_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:593、docs/wiki/concepts/framework/311_dev_tools.md:416、docs/memo/done/0046_workspace_20impl.md:30 | AGENTS.md:593 |
| Python tool | [apps/tools/optuna_metrics_gzip_test.py](../../apps/tools/optuna_metrics_gzip_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:598、docs/management/issues/issue-20261128-f0f3b8.md:40、docs/management/issues/issue-20261201-a50734.md:38 ほか 6 ファイル | AGENTS.md:598 |
| Python tool | [apps/tools/optuna_workspace_test.py](../../apps/tools/optuna_workspace_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:597、docs/management/issues/issue-20261128-f0f3b8.md:40、docs/management/issues/issue-20261201-f238d4.md:50 ほか 11 ファイル | AGENTS.md:597 |
| Python tool | [apps/tools/tb_bridge_test.py](../../apps/tools/tb_bridge_test.py) | 標準手順で検証するとき | 人間・Claude・Codex | AGENTS.md:596、docs/wiki/concepts/framework/311_dev_tools.md:425 | AGENTS.md:596 |
| Python tool | [reports/tools/stage_issue_memos.py](../../reports/tools/stage_issue_memos.py) | コミットの準備で課題のメモを部分ステージするとき | 人間・Claude・Codex | AGENTS.md:238、docs/design/160_applications_and_tools.jp.md:450、.agents/skills/README.md:23 ほか 14 ファイル | AGENTS.md:238 |
| Python tool（補助） | [reports/tools/housekeeping_candidates.py](../../reports/tools/housekeeping_candidates.py) | 定常整備で利用側の候補と実行条件を調べるとき | 人間・Claude・Codex | docs/design/160_applications_and_tools.jp.md:451、.agents/skills/anet-housekeeping/SKILL.md:58、docs/design/160_applications_and_tools.en.md:464 ほか 7 ファイル | .agents/skills/anet-housekeeping/SKILL.md:58、docs/design/160_applications_and_tools.jp.md:451 |
| Python tool | [reports/tools/wiki_support.py](../../reports/tools/wiki_support.py) | wiki のページを書く・検査するとき | 人間・Claude・Codex | AGENTS.md:511、docs/design/160_applications_and_tools.jp.md:442、.agents/skills/README.md:39 ほか 127 ファイル | AGENTS.md:511 |
| 設計の記録 | [docs/adr](../adr)（114 件） | 契約・構造を変えるとき。ファイル名の決定文を領域の語で絞る | 人間・Claude・Codex | AGENTS.md:476、CONTEXT.md:276、README.md:60 ほか 314 ファイル | AGENTS.md:476 |
| 指示文書 | [docs/memo](../memo)（直下 205・done 240・frozen 6・dropped 2） | RFD は指示、状態と順序は課題。過去の保管場所も検索する | 人間・Claude・Codex | CONTEXT.md:276、README.md:59、docs/design/010_framework_overview.jp.md:19 ほか 678 ファイル | CONTEXT.md:276 |
| 課題記録 | [docs/management/issues](../management/issues)（単票 654 件） | 課題の一覧・起票・判定、RFD の起票と実装の完了 | 人間・Claude・Codex | AGENTS.md:252、README.md:58、docs/design/160_applications_and_tools.jp.md:446 ほか 158 ファイル | AGENTS.md:252 |

## 表 2 作業から読む文書

レビュー観点は `docs/quality/`、protocol.md と registry.md は `docs/process/`、番号で示す設計文書は `docs/design/` にある。根拠の行番号はリンク先の原文で数えた。

| これから何をするか | 読むもの（文書と章） | 読まなくてよいとき | 根拠 |
|---|---|---|---|
| C++ を書く・直す | docs/quality/impl.md の「C++ コード」「名前」「コメントと TODO」「計測」「GetScalar」「所有権」「ログ」「失敗の扱い」 | C++ を変えないとき | AGENTS.md:49「作業ごとに読むもの」 |
| Python・Java・PowerShell を書く・直す | docs/quality/impl.md の「コメントと TODO」「ログ」 | 該当の言語を変えないとき | AGENTS.md:50 |
| 公開ヘッダ・ライブラリの境界・テストの置き場を変える | AGENTS.md「基本方針」の公開ヘッダと置き場の 6 行、docs/design/011_source_layout.jp.md、010 の「4.3 拡張点」 | 既存の境界の中で書くとき | AGENTS.md:351、docs/design/README.jp.md:37、docs/design/010_framework_overview.jp.md:157 |
| 設定ファイル、番号付き bat の `run.$` や設定キーを変える | impl.md「設定ファイル」「名前」、020 §3.6–3.7 と `rfd0072/README.md`。`check_default_leaves.py`、全キーの文字列比較と `[shipped_config]` で確認する | 設定を変えないとき。bat は内容を問わず下の Runner 起動の行も読む | AGENTS.md:51・62、docs/quality/impl.md:159–178・486、docs/design/020_user_guide_run.jp.md「3.6」「3.7」 |
| 設計・直し方・決まりの案を出す | AGENTS.md「別案の書き方」「AI エージェントの概念説明ルール」（入口の中）、直す対象の行が指すレビュー観点 | 今の決まりから外れる案がなければ「別案」だけを省く。規約を直す案の事前確認は下の行に従う | AGENTS.md:54・59・96–118 |
| RFD を起票する（グリル） | `anet-create-rfd`。protocol.md・registry.md、wiki の目録とトピック別まとめ（選ばなかった形・変えるときの条件）、rfd.md、impl.md「名前」。事例は reports/INDEX.md・reports/notes/INDEX.md と原本。グリルのまとめは `anet-summary-page` | 依頼がないときは提案まで。暫定なら正式採番・課題との連結・自己点検を行い、質疑と起票時レビューを省く | AGENTS.md:52・106・186・507、.agents/skills/anet-create-rfd/SKILL.md:16–22・157・184–201・217–229 |
| RFD を再グリルする（精査） | 起票とは別の枠で `anet-create-rfd` を使う。既存 RFD と引用 ADR を読み、確定事項を開き直す条件を確かめ、改訂履歴を冒頭の引用行へ残す | 暫定の印を外す最初のグリルは初回扱い。同じ枠で別モデルに検討を頼んでも別枠の精査は残る | docs/memo/README.md:37–38・45–48、.agents/skills/anet-create-rfd/SKILL.md:41・184–201 |
| 調整する | 人間が未決を裁定し、必要なら起票側と精査側の間を仲介する。決定は RFD だけで追える形に残す | - | docs/memo/README.md:39・48 |
| 実装計画を作る | 実装側が `anet-impl-rfd` と RFD-IMPLEMENTATION.md、RFD、protocol.md・registry.md、`anet-create-rfd` と CONTEXT-FORMAT.md・ADR-FORMAT.md、impl.md「実装計画」を読む。未決を確かめて `*_2ximpl.md` を書く | skill の実行が計画を兼ねる場合。暫定の印が残っていれば、実装前に RFD のレビューを受ける | docs/memo/README.md:40–41、.agents/skills/anet-impl-rfd/SKILL.md:18–50 |
| 編集前に範囲と契約を確認する | 関連設計、近いコード・テスト・設定を確認する。命名や別の呼び方を検討するときは CONTEXT.md を引く。`anet-impl-rfd` では CONTEXT.md と関連 ADR も読む。既存の構造を変える提案は wiki から RFD・ADR へ。冗長に見える処理の整理、対象変更のレビュー、既存判断との矛盾でも ADR を確かめる | バグ修正、テスト・ログ・計測の追加、既存 RFD に沿う実装は ADR の確認を省ける。`anet-impl-rfd` の必読資料と設計文書の条件は残る | AGENTS.md:150–156・474–493・508・526–533、.agents/skills/anet-impl-rfd/SKILL.md:26–50 |
| 実装し、設定と説明をそろえる | コード変更と挙動の変わる設定変更には TDD を適用する。`tdd` が利用できる場合はその手順も読む。設定変更は 020 §3 も同時に直す。`apps/runner/config/` と番号付き bat は、変更の直前に番号付き bat と Runner の両方を調べる。どちらかが動いていれば、走行中のものと変更する値を開発者に知らせて続行を確認する | 対象外のファイルの編集ならプロセスの確認を省く。設定に影響しなければ 020 の更新を省く | .agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:140–149・186–188、docs/quality/impl.md「設定ファイル」 |
| ユーザーの判断を RFD の工程の外で規約・コード・設定・プロセスに入れる | AGENTS.md「設計判断の記録(ADR)を起こす条件」、`anet-create-rfd/ADR-FORMAT.md` の「When to offer an ADR」 | RFD の工程の中（`anet-create-rfd`・`anet-impl-rfd` が扱う）、設計の判断が要らない「この場で直す」 | AGENTS.md:495、.agents/skills/anet-create-rfd/ADR-FORMAT.md:29 |
| 新しい名前を付ける | CONTEXT.md（`_Avoid_` を含む）、impl.md の「名前」、AGENTS.md「AI エージェントの応答言語ルール」の避ける語の表 | 新しい名前を決めないとき。既存の概念に別名を付ける場合も読む | AGENTS.md:524–534、docs/quality/impl.md「名前」 |
| 検証する | 領域の設計文書のテスト章 → `src/core/base/testdata/rfdNNNN/README.md`、AGENTS.md「検証」の標準手順 | 実行できなかった検証は理由を明記する | AGENTS.md:181・570 |
| ビルドが詰まる | docs/design/040_development_environment.jp.md の「6. CLI によるビルド・テスト」「8. トラブルシューティング」、AGENTS.md「AI エージェントでのビルド注意事項 (Windows/MSVC)」 | ビルドしない作業 | AGENTS.md:538・626、docs/design/040_development_environment.jp.md:364・498 |
| レビューする | 単独で `anet-review` を呼ぶときは protocol.md の 2 節と 3.3 節、対象別の観点を読む。工程内ではその工程の手順に従い、実装側が計画と実装を自己点検してレビューに出す。途中で直した RFD は別に確認する。起票側も成果を読む | 暫定起票と前提待ちで止まった時点。前提をそろえてグリルを終えるか、暫定のまま実装へ進むときに確認する | docs/memo/README.md:37–42、.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md:198–203・221–225、.agents/skills/anet-review/SKILL.md:15 と「3. 呼ぶ」 |
| 人間のレビュー・コミットの準備 | コミットの前に人間がレビューする。`anet-prepare-commit` は文案と、選んだ課題の解決・ステージまで。`anet-prepare-commit-stage` でも解決候補は先に確認する。commit と push は人間が行う | 工程の途中やサブエージェントの立場では準備を提案しない | docs/memo/README.md:42–43、AGENTS.md:238・320–343、.agents/skills/anet-prepare-commit-stage/SKILL.md:12–19 |
| ブランチを main へ取り込む・マージの衝突を解く | `anet-merge-branch` の「6. 区画ごとに解く」の表。skill 自体の起動は開発者がブランチ名を渡して明示したときに限る | 取り込みも衝突の解消も行わないとき | AGENTS.md:56、.agents/skills/anet-merge-branch/SKILL.md:3・54 |
| 作業の場所（ワークツリー・別の checkout）を増やしたくなったとき | AGENTS.md「Git 操作・コミットメッセージルール」のワークツリーの段落。作る前に開発者に聞く | 開発者が用意した場所か、作るよう指示された場所で作業するとき | AGENTS.md:240 |
| 設計文書・ユーザーガイドを書く | impl.md の「検証と報告」 | - | AGENTS.md:53 |
| AGENTS.md・レビュー観点・プロセス契約・エージェント定義を直す（直し方の案を出す） | impl.md「検証と報告」と直す観点の「位置づけ」。プロセス契約とレビューエージェントの定義を直す案では registry.md「読み替え表」の前文も読む | - | AGENTS.md:54 |
| skill を書く・直す | impl.md の「skill」、`.agents/skills/README.md` | - | AGENTS.md:55 |
| ユーザー単位の hook を入れる・直す | .agents/user-hooks/README.md。直したら、リポジトリの控えにも写す | リポジトリ単位の hook を直すとき（正本は `.agents/hooks/`） | .agents/user-hooks/README.md:3・5・25 |
| 手戻りからハーネスを直す | `anet-improve` | 明示起動か、`anet-create-rfd`・`anet-impl-rfd` の完了報告の候補で選ばれたとき以外 | .agents/skills/anet-improve/SKILL.md:10、.agents/skills/README.md:33 |
| 会話のまとめページを作る・更新する | `anet-summary-page` で作成・更新・引き継ぎを判定する。引継ぎ文なしで前の会話を続けるときもページを探す。場面に合う指針だけ読む | 起動表のどれにも当たらないとき。ユーザーと話さないサブエージェントと Plan Mode の扱いは同表を参照 | AGENTS.md:106・107、.agents/skills/anet-summary-page/SKILL.md:16–23・29・70、docs/process/summary-page/README.md「場面の一覧」 |
| Runner を起動する（smoke・Run・bat） | 020 の「2.3 最初に確認する設定」「3.8 確認方法とよくあるエラー」「4.1 標準起動」 | この行による自己点検は無い | AGENTS.md:57・61–62、docs/design/020_user_guide_run.jp.md「2.3」「3.8」「4.1」 |
| Run を分析する | 030 §6 と `inspect_run.py`。Atari-5 は `atari5.py`。結論を出す前に wiki を引き、RFD の背景か実験記録に書くかを確かめる | Run 名だけの提示も分析の依頼として扱う | AGENTS.md:507・747–752・774、docs/design/030_user_guide_analysis.jp.md「6. `inspect_run.py`でRunを検査・抽出する」 |
| 実験記録を書く | AGENTS.md「実験記録と実効 config の保存ルール」と docs/experiments/README.md。書いたら同じ会話で `anet-ingest-wiki` を使う | 本文に出る学習 Run 以外、`tmp` が付いた Run、評価専用の Run は config を複製しない | AGENTS.md:713–727・747、docs/experiments/README.md |
| anet の実験・実装・過去の判断・外の事例の質問に答える | `anet-query-wiki` で目録と出典を読む。別の Env へ知見を持ち込む前にも別名を含めて引く | 調査なしで答えられる質問。別の Env に持ち込む場合の条件は残る | AGENTS.md:507–510 |
| 開発者の判断や見立てを記録する | AGENTS.md「発言の記録の基準」。開発者の見立てや調べた答えは `anet-query-wiki` の手順でその応答中に記録する。確認を要する発言は確認済みの範囲だけ書く | 対象発言がないとき。Plan Mode では書く内容と記録先を計画に残す | AGENTS.md:510・514–522、.agents/skills/anet-query-wiki/SKILL.md:12–15 |
| 課題を扱う | `anet-create-issue`・`anet-list-issues`・`anet-update-issue`、docs/process/numbering.md | 工程の途中の未決はまず作業記録へ貯める | .agents/skills/anet-create-issue/SKILL.md:239–251、docs/process/numbering.md |
| 調査（サーベイ・論文解説）をする | `anet-survey-queue`、reports/INDEX.md。`survey` か `paper-details` の skill が要る | テーマ指定がなくキューも空なら終了 | .agents/skills/anet-survey-queue/SKILL.md:10・20–21、reports/INDEX.md |
| 定常整備をする | `anet-housekeeping` で組み込みと利用側の候補を調べる。対象と順序の了承後に各 skill を実行する | 利用側の登録ファイルがなければ追加候補の検査を省く | .agents/skills/anet-housekeeping/SKILL.md:30・44・58・83–87 |

図の「計画と実装」には実装計画、編集前の条件読み、編集が入る。設定を変更するときは 020 §3 も同時に直す。「検証」では領域のテスト章から testdata の README に進む。「人が確認」にはコミット前の人間の確認と、その後のコミットをまとめた（docs/memo/README.md「工程と担当」）。

## 表 3 AGENTS.md の節の配置

見出し `##` の行から次の `#` または `##` の直前までを数えた。「常時必要」は入口に残す節。「条件付き」の分類は移設が決まったことを示さない。移設候補の根拠は RFD0199 の未決表と ADR 0061 である。

| 節名 | 行数 | 分類 | 移設先候補 | 根拠 |
|---|---:|---|---|---|
| Viewing UTF-8 Japanese Text in AI Agent Terminals on Windows | 23 | 常時必要 | 入口に残す（文字化けしたまま入口を読まないため） | AGENTS.md:3 |
| プロジェクト概要 | 17 | 常時必要 | 入口に残す | AGENTS.md:28 |
| 作業ごとに読むもの | 19 | 常時必要 | 入口に残す | AGENTS.md:45 |
| AI エージェントの応答言語ルール | 32 | 常時必要 | 入口に残す（避ける語の表は RFD と実装の観点の検索の正本を兼ねる） | AGENTS.md:64 |
| AI エージェントの概念説明ルール | 14 | 常時必要 | 入口に残す（会話のまとめページの始める時機の 2 行を含む。どの会話にも当てる） | AGENTS.md:96 |
| 別案の書き方 | 10 | 常時必要 | 入口に残す（案を出すどの応答にも当てる） | AGENTS.md:110 |
| 人間へ提示するコマンドの書き方 | 30 | 常時必要 | 入口に残す（群の見出しによる。要るのはコマンドを示す応答だけ） | AGENTS.md:120 |
| AI エージェントの作業ルール | 40 | 常時必要 | 入口に残す（「RFD が要りそうなとき」の 5 行を含む） | AGENTS.md:150 |
| LLM コーディング規律 (karpathy-guidelines) | 11 | 常時必要 | 入口に残す（群の見出しによる。全文は karpathy-guidelines の skill にある） | AGENTS.md:190 |
| 編集しない・慎重に扱う領域 | 12 | 常時必要 | 入口に残す | AGENTS.md:201 |
| 改行と文字コード | 9 | 常時必要 | 入口に残す（群の見出しによる。要るのはファイルを書くときだけ） | AGENTS.md:213 |
| 長時間のビルド・テスト・バッチ検証 | 12 | 常時必要 | 入口に残す（群の見出しによる。要るのは長時間の処理を流すときだけ） | AGENTS.md:222 |
| Git 操作・コミットメッセージルール | 111 | 常時必要 | 入口に残す。うちコミットメッセージの書き方と Topic の表の 69 行（AGENTS.md:242〜310）は、RFD0199 の U4 が docs/rules/commit-message.md へ移す候補にする（暫定） | AGENTS.md:234 |
| 基本方針 | 18 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い）。公開ヘッダ・テストの置き場の行は docs/design/011_source_layout.jp.md と重なる | AGENTS.md:347 |
| クリーンブレーク方針 | 23 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い。ADR 0061 が原則の移設を退けた） | AGENTS.md:365 |
| 汎用機構と利用側の責任境界 | 42 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い） | AGENTS.md:388 |
| Fail-Fast 原則 | 30 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い。ADR 0061 が原則の移設を退けた）。移すなら docs/quality/impl.md の「失敗の扱い」 | AGENTS.md:430 |
| 設定値の扱い | 14 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い。ADR 0061 が原則の移設を退けた）。移すなら docs/quality/impl.md の「設定ファイル」 | AGENTS.md:460 |
| 設計判断の記録(ADR)を読む条件 | 21 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い） | AGENTS.md:474 |
| 設計判断の記録(ADR)を起こす条件 | 10 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い）。移すなら .agents/skills/anet-create-rfd/ADR-FORMAT.md | AGENTS.md:495 |
| wiki(docs/wiki)を引く条件 | 9 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い）。移すなら docs/wiki/README.md（読む条件は入口に残す） | AGENTS.md:505 |
| 発言の記録の基準 | 10 | 条件付き | wiki の記録手順 | AGENTS.md:514 |
| 用語(CONTEXT.md)を引く条件 | 12 | 条件付き | RFD0199 の暫定の既定は移さない（U3、設計原則の扱い）。移すなら docs/quality/impl.md の「名前」 | AGENTS.md:524 |
| ビルド | 32 | 条件付き | docs/rules/build.md（RFD0199 の U1（ビルドと検証）。暫定） | AGENTS.md:538 |
| 検証 | 34 | 条件付き | docs/rules/build.md（RFD0199 の U1（ビルドと検証）。暫定。docs/quality/impl.md と比べる案がある） | AGENTS.md:570 |
| Python 補助ツールの実行 | 22 | 条件付き | docs/rules/build.md（RFD0199 の U1（ビルドと検証）。暫定） | AGENTS.md:604 |
| AI エージェントでのビルド注意事項 (Windows/MSVC) | 49 | 条件付き | docs/rules/build.md（RFD0199 の U1（ビルドと検証）。暫定） | AGENTS.md:626 |
| Run 命名・後片付けルール | 36 | 条件付き | docs/rules/run.md（RFD0199 の U2（Run の規約）。暫定） | AGENTS.md:677 |
| 実験記録と実効 config の保存ルール | 32 | 条件付き | docs/rules/run.md（RFD0199 の U2（Run の規約）。暫定） | AGENTS.md:713 |
| AI エージェントのRun結果分析ルール | 53 | 条件付き | docs/rules/run.md（RFD0199 の U2（Run の規約）。暫定） | AGENTS.md:745 |
| 集計 | 全 30 節・787 行 | 常時必要 13 節・340 行、条件付き 17 節・447 行 | 条件付きが移設の検討対象。どの作業からも到達しない節は 0 | AGENTS.md:3–797 の `##` 見出し |

## 表 4 skill 在庫

project は 26 本、実体コピーは片側 62 ファイル。user-level 直下で `SKILL.md` を持つディレクトリのうち、project にない名前は Claude 側 37 本、Codex 側 42 本。両方の user-level にある名前は 40 本（project と同名の 4 本を含む）で、Claude 側だけが 1 本、Codex 側だけが 6 本。比較した単位は `~/.claude/skills` と `~/.agents/skills` の直下である。個々の所在と shadow は個人版で示す。

| 名前 | ファイル | 所在 | 実体コピーの同期 | shadow（Claude 側 / Codex 側） | Codex 表示名 | 根拠 |
|---|---|---|---|---|---|---|
| README.md | README.md | project（共通） | 一致 | 対象外 | 無 | .agents/skills/README.md・.claude/skills/README.md |
| anet-archify-atlas | anet-archify-atlas/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/SKILL.md・.claude/skills/anet-archify-atlas/SKILL.md |
| anet-archify-atlas | anet-archify-atlas/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/agents/openai.yaml・.claude/skills/anet-archify-atlas/agents/openai.yaml |
| anet-archify-atlas | anet-archify-atlas/references/atlas-contract.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-archify-atlas/references/atlas-contract.md・.claude/skills/anet-archify-atlas/references/atlas-contract.md |
| anet-audit | anet-audit/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-audit/SKILL.md・.claude/skills/anet-audit/SKILL.md |
| anet-audit | anet-audit/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-audit/agents/openai.yaml・.claude/skills/anet-audit/agents/openai.yaml |
| anet-create-issue | anet-create-issue/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-issue/SKILL.md・.claude/skills/anet-create-issue/SKILL.md |
| anet-create-issue | anet-create-issue/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-issue/agents/openai.yaml・.claude/skills/anet-create-issue/agents/openai.yaml |
| anet-create-rfd | anet-create-rfd/ADR-FORMAT.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/ADR-FORMAT.md・.claude/skills/anet-create-rfd/ADR-FORMAT.md |
| anet-create-rfd | anet-create-rfd/CONTEXT-FORMAT.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/CONTEXT-FORMAT.md・.claude/skills/anet-create-rfd/CONTEXT-FORMAT.md |
| anet-create-rfd | anet-create-rfd/OTHER-MODEL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/OTHER-MODEL.md・.claude/skills/anet-create-rfd/OTHER-MODEL.md |
| anet-create-rfd | anet-create-rfd/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/SKILL.md・.claude/skills/anet-create-rfd/SKILL.md |
| anet-create-rfd | anet-create-rfd/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-create-rfd/agents/openai.yaml・.claude/skills/anet-create-rfd/agents/openai.yaml |
| anet-harness-map | anet-harness-map/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/SKILL.md・.claude/skills/anet-harness-map/SKILL.md |
| anet-harness-map | anet-harness-map/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/agents/openai.yaml・.claude/skills/anet-harness-map/agents/openai.yaml |
| anet-harness-map | anet-harness-map/references/harness-map-contract.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-harness-map/references/harness-map-contract.md・.claude/skills/anet-harness-map/references/harness-map-contract.md |
| anet-housekeeping | anet-housekeeping/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-housekeeping/SKILL.md・.claude/skills/anet-housekeeping/SKILL.md |
| anet-housekeeping | anet-housekeeping/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-housekeeping/agents/openai.yaml・.claude/skills/anet-housekeeping/agents/openai.yaml |
| anet-impl-rfd | anet-impl-rfd/RFD-IMPLEMENTATION.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md・.claude/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md |
| anet-impl-rfd | anet-impl-rfd/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/anet-impl-rfd/SKILL.md・.claude/skills/anet-impl-rfd/SKILL.md |
| anet-improve | anet-improve/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-improve/SKILL.md・.claude/skills/anet-improve/SKILL.md |
| anet-improve | anet-improve/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-improve/agents/openai.yaml・.claude/skills/anet-improve/agents/openai.yaml |
| anet-ingest-wiki | anet-ingest-wiki/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-ingest-wiki/SKILL.md・.claude/skills/anet-ingest-wiki/SKILL.md |
| anet-ingest-wiki | anet-ingest-wiki/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-ingest-wiki/agents/openai.yaml・.claude/skills/anet-ingest-wiki/agents/openai.yaml |
| anet-lint-wiki | anet-lint-wiki/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-lint-wiki/SKILL.md・.claude/skills/anet-lint-wiki/SKILL.md |
| anet-lint-wiki | anet-lint-wiki/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-lint-wiki/agents/openai.yaml・.claude/skills/anet-lint-wiki/agents/openai.yaml |
| anet-list-issues | anet-list-issues/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-list-issues/SKILL.md・.claude/skills/anet-list-issues/SKILL.md |
| anet-list-issues | anet-list-issues/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-list-issues/agents/openai.yaml・.claude/skills/anet-list-issues/agents/openai.yaml |
| anet-merge-branch | anet-merge-branch/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-merge-branch/SKILL.md・.claude/skills/anet-merge-branch/SKILL.md |
| anet-merge-branch | anet-merge-branch/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-merge-branch/agents/openai.yaml・.claude/skills/anet-merge-branch/agents/openai.yaml |
| anet-prepare-commit | anet-prepare-commit/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit/SKILL.md・.claude/skills/anet-prepare-commit/SKILL.md |
| anet-prepare-commit | anet-prepare-commit/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit/agents/openai.yaml・.claude/skills/anet-prepare-commit/agents/openai.yaml |
| anet-prepare-commit-stage | anet-prepare-commit-stage/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit-stage/SKILL.md・.claude/skills/anet-prepare-commit-stage/SKILL.md |
| anet-prepare-commit-stage | anet-prepare-commit-stage/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-prepare-commit-stage/agents/openai.yaml・.claude/skills/anet-prepare-commit-stage/agents/openai.yaml |
| anet-query-wiki | anet-query-wiki/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-query-wiki/SKILL.md・.claude/skills/anet-query-wiki/SKILL.md |
| anet-query-wiki | anet-query-wiki/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-query-wiki/agents/openai.yaml・.claude/skills/anet-query-wiki/agents/openai.yaml |
| anet-review | anet-review/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-review/SKILL.md・.claude/skills/anet-review/SKILL.md |
| anet-review | anet-review/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-review/agents/openai.yaml・.claude/skills/anet-review/agents/openai.yaml |
| anet-stats | anet-stats/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-stats/SKILL.md・.claude/skills/anet-stats/SKILL.md |
| anet-stats | anet-stats/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-stats/agents/openai.yaml・.claude/skills/anet-stats/agents/openai.yaml |
| anet-summary-page | anet-summary-page/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-summary-page/SKILL.md・.claude/skills/anet-summary-page/SKILL.md |
| anet-summary-page | anet-summary-page/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-summary-page/agents/openai.yaml・.claude/skills/anet-summary-page/agents/openai.yaml |
| anet-survey-queue | anet-survey-queue/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-survey-queue/SKILL.md・.claude/skills/anet-survey-queue/SKILL.md |
| anet-survey-queue | anet-survey-queue/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-survey-queue/agents/openai.yaml・.claude/skills/anet-survey-queue/agents/openai.yaml |
| anet-translate-docs | anet-translate-docs/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-translate-docs/SKILL.md・.claude/skills/anet-translate-docs/SKILL.md |
| anet-translate-docs | anet-translate-docs/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-translate-docs/agents/openai.yaml・.claude/skills/anet-translate-docs/agents/openai.yaml |
| anet-update-issue | anet-update-issue/SKILL.md | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-update-issue/SKILL.md・.claude/skills/anet-update-issue/SKILL.md |
| anet-update-issue | anet-update-issue/agents/openai.yaml | project（共通） | 一致 | 個人版に記録 | あり | .agents/skills/anet-update-issue/agents/openai.yaml・.claude/skills/anet-update-issue/agents/openai.yaml |
| grill-me | grill-me/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/grill-me/SKILL.md・.claude/skills/grill-me/SKILL.md |
| handoff | handoff/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/handoff/SKILL.md・.claude/skills/handoff/SKILL.md |
| improve-codebase-architecture | improve-codebase-architecture/DEEPENING.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/DEEPENING.md・.claude/skills/improve-codebase-architecture/DEEPENING.md |
| improve-codebase-architecture | improve-codebase-architecture/HTML-REPORT.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/HTML-REPORT.md・.claude/skills/improve-codebase-architecture/HTML-REPORT.md |
| improve-codebase-architecture | improve-codebase-architecture/INTERFACE-DESIGN.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/INTERFACE-DESIGN.md・.claude/skills/improve-codebase-architecture/INTERFACE-DESIGN.md |
| improve-codebase-architecture | improve-codebase-architecture/LANGUAGE.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/LANGUAGE.md・.claude/skills/improve-codebase-architecture/LANGUAGE.md |
| improve-codebase-architecture | improve-codebase-architecture/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/improve-codebase-architecture/SKILL.md・.claude/skills/improve-codebase-architecture/SKILL.md |
| karpathy-guidelines | karpathy-guidelines/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/karpathy-guidelines/SKILL.md・.claude/skills/karpathy-guidelines/SKILL.md |
| tdd | tdd/SKILL.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/SKILL.md・.claude/skills/tdd/SKILL.md |
| tdd | tdd/deep-modules.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/deep-modules.md・.claude/skills/tdd/deep-modules.md |
| tdd | tdd/interface-design.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/interface-design.md・.claude/skills/tdd/interface-design.md |
| tdd | tdd/mocking.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/mocking.md・.claude/skills/tdd/mocking.md |
| tdd | tdd/refactoring.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/refactoring.md・.claude/skills/tdd/refactoring.md |
| tdd | tdd/tests.md | project（共通） | 一致 | 個人版に記録 | 無 | .agents/skills/tdd/tests.md・.claude/skills/tdd/tests.md |

## 発見事項

### shadow

Claude 側は 4 本（うち中身違い 4 本）、Codex 側は 4 本（うち中身違い 4 本）。どの skill かは個人版に記録した。

### 実体コピーのドリフト

0 本。`diff -rq` で `.agents/skills` と `.claude/skills` を比べると、README と付属ファイルを含む 62 ファイルが一致した。

### 欠落

- 末尾の 2 章にテスト章が無い 1xx・2xx の設計文書は 3 本。212_rnd_lifelong_novelty.jp.md は「9. 背景、実装と検証」、216_top_episode_memory.jp.md は「4. ログと検証」「5. 実装と検証の記録」で、検証の章はあるが章題が「テスト」でない。220_atari_env.jp.md は「6. ビルド統合」「7. 関連文書」で、テスト章が無い（docs/design の各文書の `##` 見出し）。
- 検証資材の README は 47 本。うち 38 本はテスト章から、8 本は他の章からだけ引かれる。後者は 212 §9 の rfd0123・rfd0130・rfd0191、216 §5 の rfd0201・rfd0218、220 §6 の rfd0082・rfd0099・rfd0221。日本語版の設計文書にある相対リンク 82 本のうち、テスト章は 55 本、その他は 27 本（表 1）。
- AGENTS.md:602 が指す「テストと拡張時の確認事項」は 10 本。「テスト」だけの章は 4 本（011・115・155・230）、「テストと変更時の確認事項」は 1 本（160）。011 は番号がなく、番号付きのテスト章は §4・§7・§8・§9・§10・§12・§14 に分かれる。
- `src/core/base/testdata/rfd0215/README.md` は、設計文書のどの章からも引かれていない（前回からの続き）。参照元は docs/memo/0215_muzero_audit_fixes_20impl.md の 52 行目と 120 行目だけで、120 行目は設計 110 への索引追加を見送ったと書く。MuZero 専用の設計文書は無く、MuZero に触れる 110 のテスト章にも載っていない。
- `.agents/skills/README.md` は、プロジェクト固有の skill の Codex 向けの表示名が各 `agents/openai.yaml` にあると書くが、anet-impl-rfd には `agents/openai.yaml` が無い（.agents/skills/README.md の「プロジェクト固有」、表 4）。
- Windows Build の `pull_request` と AI レビューの `push` はいずれも `branches: [ ]`。手動実行の定義はあるが、この記述だけから自動実行の成否は決められない（表 1 の CI 4 行、docs/memo/0156_cicd_improvement_10rfd.md:15・27）。Pages は main の `docs/**` と Pages 定義の変更または手動実行、release は `v*` タグの push または手動実行が対象。
- docs/design/optuna.md は設計文書の名前の規則（`NNN_名前.jp.md`）の外にあり、表 1 の対象に入らない。030・140・160 から引かれている。
- `.agents/user-hooks/README.md` を指すのは、道具が作り直すファイルの一覧（docs/wiki/concepts/framework/311_dev_tools.md:391）だけで、README.md・AGENTS.md・設計 160 からの案内が無い。ユーザー単位の設定との同期は手作業である（同 README:25）。

### 死んだ動線

0 件。表 1 の全 119 行に参照元がある。rfd0215 の README は設計文書からは見つからないため、上の「欠落」に示した実装計画の 1 本を手掛かりにする。

### 機械化点

- 実体コピーの比較（`.agents/skills` と `.claude/skills` の中身の比較）を CI か hook で回せる。
- testdata の README が設計文書のテスト章から引かれているかを、追加のたびに検査できる（rfd0215 のような取りこぼしを拾う）。
- 設計文書のテスト章の章題を 1 つに揃えれば、末尾 2 章の検査を章題の一致で機械化できる。
- AGENTS.md「作業ごとに読むもの」の各行と表 2 の対応、表 1 の行番号と実際のリンク先を検査できる。
- CI のパス条件化は、既に条件がある Pages を除いて検討する。ファイル名を変えたときは旧名を挙げた箇所も探す。

### evidence gap

- 定常整備の予算指定について、`.agents/skills/README.md:13` は Codex で必須、`.agents/skills/anet-housekeeping/SKILL.md:16・24` は省略時に S としている。
- `.agents/skills/README.md:35` と `.agents/skills/anet-housekeeping/SKILL.md:38` は Atlas を定常整備に含める。`.agents/skills/README.md:21` と `.agents/skills/anet-archify-atlas/SKILL.md:3・12` は明示的な呼び出しに限っている。

- 参照元は、上記 revision で追跡するファイルの作業時点の本文で調べた。表 1 の単票数だけは当日の監査で追加した分も含む。課題一覧は対象を絞るため、全単票と行数が異なる。ADR は決定文、docs/memo は README を除いた Markdown の数で、直下は RFD 128 本と実装計画 77 本。
- `rg` でソース、文書、設定、スクリプトとワークフローを検索し、リポジトリ相対の記載や文書からの相対パスを照合した。設計文書・Python・CI はファイル名の言及も含む。ルートの README は相対リンクに限り、フォルダは配下へのリンクも含む。
- 自分自身、同じ集計対象フォルダの中、翻訳元ヘッダー、生成済みの図とその索引、動線マップ用の skill、CHANGELOG、統計・定常整備の出力、wiki のサマリ、外部ライブラリは数えない。
- 件数は参照元ファイルの数。同じファイルの中では最初に該当した行を挙げた。例は入口、設計の日本語版、skill などの順で選んだ。
- どのファイルから名指しされるかと、実際に読んだ回数は別である。動的な参照と同名 skill の起動順、CI の実行結果はこの調査からは分からない。
- docs/memo/README.md「工程と担当」では起票と精査を分ける。RFD0230〜0236 の冒頭の引用で改訂が分かるのは RFD0232:5 と RFD0236:4（再グリルと明記）。RFD0231:3 の別モデルの検討は再グリルの代わりにはならない。担当枠を履歴に書かないため、両工程を別の枠で行ったかは確認できない。
