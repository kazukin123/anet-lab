---
title: 開発プロセス・開発ツール・テスト基盤（311）
page_kind: フレームワーク
aliases:
  - 311_dev_tools
  - 開発プロセス
  - テスト基盤
  - MKLDNN
  - oneDNN
  - リリース
  - release
  - CPack
  - 台帳
  - issue
  - 課題記録
  - 索引のissue
  - RFDの課題
  - rfd欄
  - RFD
  - 文書の呼び名
  - 4桁の番号
  - Obsidian
  - まとめページ
  - summary page
  - anet-summary-page
  - 要約
  - compaction
  - hook
  - compact_cue
description: 開発・検証、分析ツール、探索harnessとCIの関係を引く
updated: 2026-12-30
---
# 開発プロセス・開発ツール・テスト基盤（311）

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [フレームワーク](../../index.md#フレームワーク)

## 概要・責務

- CLIはGUIによる標準開発を補い、AIエージェントのビルド・検証とCI相当の再現、問題の診断に使う（出典: [開発環境構築ガイド](../../../design/040_development_environment.jp.md)、§1.1・§2.4）。
- Optuna harnessの共通runtimeは探索、実行、集計、成果物を扱い、RunnerProcessManagerが子processの起動・timeout・中断・終了を管理する（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§2.3・§3.3・§7.3）。
- apps/toolsのOptuna harnessはRunner子processとRun artifactの境界を扱い、workspace共通基盤と補助launcherを接続する（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§2.3・§3.3・§6）。
- wikiの取り込み・点検は正本のまとめと機械的な一覧を保ち、issueの道具はINDEXとトピック別まとめの課題区画を更新する（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- wiki_support.pyのscanは、材料・blob・リンクと実装済みのRFDの取り込み漏れを読み取りだけで返す。RFDの実装済みは、そのRFDを指す課題の判定と状態から導く。mapsはINDEXと、トピック別まとめのファイル・RFDの一覧・課題の区画を作り直し、RFDの一覧はファイルに触れたコミットの件名から作る（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- stage_issue_memos.pyは、課題の管理外のメモ（priority・memo・tags）の変更だけを欄の単位でindexへ載せ、Obsidianでの手入れを、同じファイルにあるAIの作業の変更と分けてコミットできるようにする（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- reports/toolsの統計ツールと、各CI workflowの個別の概要・責務は、設計文書に記述なし。
- `scan` はログの blob とサマリの「元の材料」にある blob を別々に照合する。サマリの欠落・古い blob は取り込み待ちとし、原本が消えたサマリと外から入るリンク切れは警告で示す（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- `reports/tools/chat_utterances.py` は、会話の記録（Claude Code と Codex の `*.jsonl`）から、開発者の発言の行だけを、語か期間で引く読み取りだけの道具である。道具の結果、環境が差し込んだ行、通知、サブエージェントの会話、質問欄への返答、人の操作でない起動の会話は返さない（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4・§8）。

## 成立の経緯

- 2026-08-10: Run 分類は物理 workspace フォルダで行い、workspace を自己完結の箱とする（出典: [ADR 0021](../../../adr/0021-run-classification-by-workspace-folder.md)）。
- 2026-08-12: MLflow DB は選択 workspace の runs 配下に置く（出典: [ADR 0022](../../../adr/0022-mlflow-database-lives-with-workspace-runs.md)）。
- 2026-08-12: Workspace 機構(Run 分類の物理フォルダ化と Runner/Viewer/optuna 統合)（出典: [RFD0046](../../../memo/done/0046_workspace_10rfd.md)、題・目的）。
- 2026-08-15: AI向けRun解析CLI `inspect_run.py`（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、題・目的）。
- 2026-08-17: interval 発火の bucket-crossing 化 と perf メトリクスの時間重み EMA 化（出典: [RFD0053](../../../memo/done/0053_interval_gate_perf_ema_10rfd.md)、題・目的）。
- 2026-08-17: 解析用メタデータは Runner が出力し、解析側は設定から再導出しない（出典: [ADR 0029](../../../adr/0029-analysis-metadata-emitted-by-runner.md)）。
- 2026-08-21: DropMerge探索を起動するOptuna harnessを追加した（出典: [RFD0016](../../../memo/done/0016_dropmerge_optuna_10rfd.md)、題・目的）。
- 2026-08-21: 043: GitHub Actions リリースパッケージング(実行用 bin パッケージ)（出典: [RFD0043](../../../memo/done/0043_release_packaging_10rfd.md)、題・目的）。
- 2026-08-23: グリルの開始時にゴールをそろえ、実例で裏付けられる範囲を絞り、最後に設計全体を簡素化の観点から見直す手順を足した（出典: [RFD0058](../../../memo/done/0058_grill_simplification_pass_10rfd.md)、§2〜§4）。
- 2026-09-05: メトリクス trace チャネル: 統計（scalar）とは別に「1 件 = 1 レコード」を識別子付きで出す（出典: [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md)、題・目的）。
- 2026-09-05: 個体メトリクスは trace チャネルで出し、評価セッションは採用 episode ごとの EpisodeEndEvent と SessionEndEvent を分けて発火する（出典: [ADR 0037](../../../adr/0037-metrics-trace-channel-and-session-end-event.md)）。
- 2026-09-19: Actor 設定カタログと eval スロットごとの方策 / network 指定（出典: [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md)、題・目的）。
- 2026-09-20: ReplayBuffer の観測履歴を 384 条件で再現するアッセイと実行手順を整備した（出典: [RFD0078](../../../memo/done/0078_replay_frame_history_integrity_10rfd.md)、確定事項の検証と §7.2）
- 2026-09-22: 終了時の評価セッション排水（出典: [RFD0076](../../../memo/done/0076_eval_session_drain_on_exit_10rfd.md)、題・目的）。
- 2026-09-22: 現行 checkout の規約・スキル・参照経路から、ハーネスの動線マップを再生成するスキルを整備した（出典: [RFD0080](../../../memo/done/0080_harness_map_10rfd.md)、ゴール・確定事項）
- 2026-10-03: NoisyNet で必須になった `nn_forward_key` を、旧 Run の設定で再実行する際に補う手順へ反映した（出典: [RFD0084](../../../memo/done/0084_noisynet_10rfd.md)、§11.1 の必須設定）
- 2026-10-05: Codex と Claude Code のレビューエージェント、レビュー観点、共通の作業契約を整備した（出典: [RFD0087](../../../memo/done/0087_review_agent_quality_viewpoints_10rfd.md)、§5・§6）
- 2026-10-10: 比較粒度と保存LODを改める変更に合わせ、inspect_runの現用キャッシュ判定をschema2へ追随させた（出典: [RFD0089](../../../memo/done/0089_metricsviewer_comparison_resolution_10rfd.md)、確定事項）。
- 2026-10-18: categories.jsonの対応を直し、src/apps/runner/srcのファイルを319 GUI共通基盤から110 RunnerAppへ分類するようにした（出典: [RFD0095](../../../memo/done/0095_llm_wiki_10rfd.md)、§3「実装を分ける語」）。
- 2026-10-20: 解析ツールが遷移結果のtarget env_stepを読むように移行した（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、§4.2の17・§9）。
- 2026-10-20: forward の診断に合わせ、呼び出しごとの入力と長く保持する借用の扱いを開発規約へ反映した（出典: [RFD0093](../../../memo/done/0093_attention_entropy_diagnostics_10rfd.md)、§8 の取り出し口、[実装レビュー観点](../../../quality/impl.md#所有権)）
- 2026-10-22: Evaluation Traceの読み口と表示の検証資材を整えた（出典: [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md)、§8・§10）。
- 2026-10-28: TempoRLの等価性・性能比較用に、実行体と設定の着手前snapshotを使う検証資材を整えた（出典: [RFD0103](../../../memo/done/0103_temporl_reference_alignment_10rfd.md)、§4 D14・§7）。
- 2026-10-31: リリース物の組み立て（中身・検査・zip化）をrelease.ymlのPowerShellからCMakeのinstall・CPackとワークフローpresetへ移し、GitHubを使わずに手元でも同じコマンドで作れるようにする案を暫定で起票した（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、題・§3のゴール・§4 D1・D4）。
- 2026-11-02: Claude Codeのmemoryをgit・フォルダ・正本・規約と定期的に照合して直すskill（anet-tidy-memory）と、機械的な検査を受け持つreports/tools/memory_support.py、housekeepingの候補memory-tidyを足す案を暫定で起票した（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、題・§1・§4 D9・D10）。
- 2026-11-02: 作業の状態と順序はissueが持ち、RFDは指示文書としてフォルダを動かさない（出典: [ADR 0068](../../../adr/0068-work-state-and-order-live-in-issues-prd-stays-an-instruction-document.md)）。
- 2026-11-02: 共有コア（プロセス契約・レビューエージェントの定義）とハーネスに出てくるskill・エージェント・アダプタの名前はanet-で始まる名前とし、レビューエージェントは入口のskill anet-reviewと重ならないようanet-review-agentとする（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D3）。
- 2026-11-02: 共有コアにanet-で始まるskill・エージェント・アダプタの名前を置けると補足し、名前以外はプロジェクトに依存しない文面に保つ判断を維持した（出典: [ADR 0049](../../../adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md)、冒頭の2026-11-02注記）。
- 2026-11-03: issueの一覧の見せ方（依存のツリー、スプレッドシート、見やすい表）を、発番と同じ置き場の道具と一覧のskillの引数で作る案を暫定で起票した（出典: [0187_issue_list_views](../../../memo/0187_issue_list_views_10rfd.md)、題・§1・§4 D1〜D3）。
- 2026-11-08: 課題の置き場を台帳からissue（docs/management/issues/に1課題1ファイル）に替え、課題のskillをanetのskillとして持ち、すべてのRFDにissueを伴わせて作業の状態と順序をissueで持ち、新しいRFDはフォルダを移さず起票時に正式な番号を取り、999のRFDを使われたことの無い番号へ振り直した（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、題・§1・§4 D1・D2・D9・D13・D14）。
- 2026-11-10: 課題がrfd欄でRFDを1本だけ指し（N:1）、RFDの実装済みは指す課題の判定と状態から道具が導く（出典: [ADR 0069](../../../adr/0069-issues-point-to-prds-n-to-1-and-prd-completion-is-derived.md)）。
- 2026-11-10: 課題のtypeを仕事の種類（機能追加・機能改善・性能改善・リファクタリング・不具合・不整合・調査）にし、RFD専用の索引の課題をやめて各課題がrfd欄でRFDを1本だけ指し（N:1）、RFDの実装済みを課題の判定と状態から導き、parent・depends・rfdをObsidianのリンクで書き、domain・tags・resolutionを足した（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§1・§4 D1〜D8）。
- 2026-11-11: Debug版libtorchのoneDNNのassertがテストの順序で出ないよう、基盤テストの実行体が開始時に1回MKLDNNを切り、テストの中の切り替えを消した（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、題・§3.1・§4 D1）。
- 2026-11-12: Run の失敗・WARN・INFO の線引きと、読まれない設定キーの扱いを作業規約・実装レビュー観点へ反映した（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§4 D1・D2、§6 の規約と観点）
- 2026-11-16: RFDの9xxの番号を、起票の日の順に900未満の連番へ振り直し、9xxを再び使える番号に戻す（出典: [ADR 0077](../../../adr/0077-prd-9xx-renumbered-by-creation-date-and-9xx-reusable.md)）。
- 2026-11-17: 9xxの番号のRFD 57本を、起票の日の順に132〜188へ振り直し、この振り直しを番号の不再利用の例外として9xxを再び使える番号に戻し、旧い番号を各RFDの題の直下の振り直しの行で引くようにした（wikiのRFDの一覧の道具もその行を読む）（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、題・§1.2・§4 D1〜D3・D7・D8）。
- 2026-11-18: トップの階層は、ビルドの入力・実行時の配置・実行時にできるもので分け、ビルドはappsへ直接出す（出典: [ADR 0078](../../../adr/0078-top-level-layout-separates-build-inputs-runtime-layout-and-runtime-data.md)、本文）。
- 2026-11-18: テストは自分のライブラリの内部まで読み、ほかのライブラリは公開ヘッダとテスト用の口だけを通して使う（出典: [ADR 0080](../../../adr/0080-tests-read-own-library-internals-and-reach-other-libraries-through-public-headers-and-test-support.md)、本文）。
- 2026-11-19: 置き場の規則（ビルドの入力はsrc、実行時の配置はapps、実行時にできるものはdata、配らないビルドの出力はout）、テストの参照範囲、基盤のテスト用の口を定め、テスト実行体の出力先を1か所にし、道具をapps/toolsへ集めた（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D2・D12・D13・D19・D20）。
- 2026-11-19: RFDのグリルで、goal anchorの応答に共通の前提を並べ、ゴールの合意と同じ返事で説明が要る前提の番号を受けて理解を確かめ、欠けた前提は先にそろえるかをその都度選び、RFDに前提の表を置き、RFDレビュー観点に項番43を足した。前提をそろえるためにグリルを止めたRFDでは、自己点検のあとのまとめた1問と起票の候補の提示を行わない（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§1.2・§6.1 D2〜D8・§6.2 D13・D33）。
- 2026-11-21: 実装レビュー観点に、診断が利用者の書いた完全キーを示すための確認を足した（出典: [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md)、§6.2・§6.6・§7）
- 2026-11-22: 置き場の部品の新しい機能グループ`tensor_store`を314 テンソル処理に入れることをグリルで決め、categories.jsonの314の行のmatchに`tensor_store`を足した（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§6.1のD56・§8.4の機能グループの見込み）。
- 2026-11-23: 会話の枠ごとに 1 枚のまとめページ（冒頭・いまの位置・記号の一覧に、場面ごとの節を足したもの）を、場面に入ったときか前の応答の記号を引き始めたときに作って、中身が変わった応答で更新し、Claude Code は非公開ページ、Codex は ChatGPT Sites で同じ URL のままスマホから見返せるようにした。手順は skill、始める条件は AGENTS.md、場面ごとの指針とひな形は docs/process/summary-page/ に置いた（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§1.2・§6 D1・D2・D5〜D9・D11・D25・D26）。
- 2026-11-23: 文書の呼び名をPRDからRFD（Request for Discussion）に改め、番号を0埋めの4桁にし、ファイル名・skill名・課題の欄・コミット件名・テストのタグ・道具など今使っている場所を移した。直下の文書は実装が済んだものも本文まで新しい名前に直し、改名・リンクのパスの直し・動作に効く行の直しを1回目、改名したファイルの残りの本文の語の置き換えを2回目のコミットに分け、道具は件名の旧いPRDnnnと新しいRFDnnnnの両方を日付で分けずに値で読み、定点統計は保管場所の文書の移した日を改名をたどって取るようにした（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、題・§1.2・§6 D1〜D4・D8・D17・D25）。
- 2026-11-23: 変更ごとの文書の呼び名をPRDからRFDに改め、番号を0埋めの4桁にする（RFD0195。出典: [ADR 0093](../../../adr/0093-document-term-rfd-and-four-digit-numbers.md)）。
- 2026-11-23: 観測の加工の部品の新しい機能グループ`forwarder`を、定点統計とトピック別まとめの分類（categories.json）の314へ足した（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.3 D45・§7.8）。
- 2026-11-23: 会話が要約された直後に、SessionStart（起動の理由がcompact）のhookでClaude CodeとCodexの両方に読み直しの文を差し込み、続けている工程のskillを今いる段から最後まで、作業記録と、続行中のまとめページの進行状況・案と論点の一覧の節を読み直させ、新しい会話で続けるときも同じ読み方をまとめページのskillに書き、AGENTS.mdにも読み直しの決まりを1行置く案を、グリルで決めた（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§1.2・§6 D1・D2・D4〜D7・D9）。
- 2026-11-25: 定点統計とトピック別まとめの分類（categories.json）に、PPO系の機能カテゴリ`326_ppo`の行（対象は`src/algo/ppo/`、Topicは既存の19の323_AGENT個別実装）を立て、321の`match`に`distribution`、318の`match`に`advantage`を足した（出典: [RFD0209](../../../memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md)、§7.8・§8 の分類の行・§12 U18）。
- 2026-11-28 — 作業ノートとハーネスの知見を記録する規約を整備し、サマリに `_summary` を付けて課題の RFD リンクを一意にした。（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§1.2・§8）
- 2026-11-28: `reports/` の下は、記録を作った流れ（survey スキル、paper-details スキル、作業ノート）でフォルダに分け、直下には索引だけを置く（出典: [ADR 0099](../../../adr/0099-reports-are-split-into-folders-by-the-flow-that-made-them.md)）。
- 2026-11-28: wiki の知見のページに、分野で分ける種類「ハーネス」を足し、主語に AI のエージェント、ハーネスのファイル、`src/` と `apps/` が組み込むか起動するもののほかのソフトウェアが入る知見を置く（出典: [ADR 0100](../../../adr/0100-wiki-adds-a-harness-kind-split-by-domain.md)）。
- 2026-12-01 BTR の変換、途中失敗した Optuna の試行、Viewer のキャッシュ・コピー・数列の符号化にテストを追加した（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§6・§7）。
- 2026-12-05: Run を調べる道具のテストの鍵を `game_len` から `game_steps` に改めた（出典: [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md)、§7.6）。
- 2026-12-12: 系列の保管を共通化し、従来の stacker を廃止した。（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§6）
- 2026-12-11: 報酬の設定名の移行に合わせ、既存の設定との比較を受入に加えた。（出典: [RFD0221](../../../memo/0221_atari_life_loss_penalty_10rfd.md)、§10）
- 2026-12-18: housekeeping に、使う側のリポジトリが `reports/housekeeping/candidates.json` に書いた候補の行を足す口の仕様を決めた（未実装）。行は skill の名前と前提条件のコマンド（引数の並び）を持つ。検査と起動は `reports/tools/housekeeping_candidates.py` が行い、終了値 0 で選び、1 で選ばず（標準エラーがあれば報告）、それ以外はその行だけ外して報告する。ファイルの誤りは実行案の前に全体を止める（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§4）。
- 2026-12-19: 現用の検証スクリプトの起動引数を新しい PER 設定に移し、過去の比較資料を残した（出典: [RFD0232](../../../memo/0232_per_is_weight_normalization_10rfd.md)、§7）。

## 選ばなかった形

- 容量やコピーを試すための製品用 API は増やさず、既存の呼び出し経路を使う（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§6・§7）。
- inspect_runによるcacheの生成・更新・修復・migration・削除 — 不採用: 読み取り専用の抽出ツールから分ける（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、§10）。
- inspect_runによるmetricの意味解釈・採否判断・Run ranking — 不採用: 分析の判断をツールへ統合しない（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、§10・§11）。
- inspect_runのraw全点の無制限出力・plot画像生成・interactive viewer — 不採用: 分析用の材料抽出と分ける（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、§10）。
- 監査の指摘の本文や対処方針をトピック別まとめにも要約する — 不採用: 台帳の派生一覧と同じ正本の要約が2か所になる（出典: [RFD0095](../../../memo/done/0095_llm_wiki_10rfd.md)、§1の非ゴール・§6）。
- リリースのconfigureの引数だけをpresetへ寄せる案（packageとワークフローpresetは使わない） — 不採用: 手元でリリース物を作れない（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§8）。
- apps/runner/bin/Releaseやフォルダを丸ごとリリースのzipに包む形 — 不採用: 手元の作業ツリーでは試行用のexe、管理外のDLL、Gitが無視するruns/が混ざる（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§2の9・§8）。
- exeのimportの表からリリースに入れるDLLを自動でたどる形 — 不採用: 実行時に読み込むDLL（third_party/runtime_dllsのSDL2など）を拾えない（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§2の6・§8）。
- リリースのインストーラ（NSIS・WiX・Inno Setup） — 先送り: 2GiBの上限は形式で変わらず、要求が無い。再開条件: 展開ではなくインストールで配る需要が出たとき（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§8）。
- 7Zなど圧縮率の高い形式、LibTorchのDLLを別のzipに分ける形 — 先送り: 今のzipは上限の内。再開条件: 実行用zipが2,000MBの上限に近づいたとき（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§8）。
- Linux・macOSのリリース物 — 範囲外: 先にビルドの移植が要る。再開条件: Linuxでビルドが通ったとき（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§2の14・§8）。
- windows-ci.ymlのconfigureをリリースのpresetへ寄せる — 範囲外: CIのビルド確認の関心で、156 CI/CD改善のL1で扱う。再開条件: リリースのpresetが入ったあと（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§8）。
- 依存の準備（LibTorchの取得など）をCMakeで行う — 範囲外: 環境整備は別の関心で、CUDA Toolkitの導入はCMakeで行えない。再開条件: 環境整備も1つのコマンドにしたくなったとき（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§3の非ゴール・§8）。
- memoryの点検をanet-lint-wiki（wiki_support.py）に足す形 — 不採用: wikiの点検の材料はrepoの中の文書だけで、memoryはrepoの外にありClaude Codeからしか見えない（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、§8）。
- 汎用のconsolidate-memoryをそのまま定期に回す形 — 不採用: git・フォルダ・正本・規約と照合しないので、古い状態の記述と知見の二重持ちが残る（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、§8）。
- memoryの整備の1回分の記録をreports/housekeeping/に置く形 — 不採用: repoは公開しており、memoryには私的な事柄がある（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、§3.2・§4 D6）。
- Codexのmemoryの整備 — 先送り: CodexのmemoryはCodexアプリが更新し、書き換えの可否を確かめていない。再開条件: 段階1を2回以上回し、Codexのmemoryの書き換えの可否を確かめたとき（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、§8）。
- 工程末の起票の区分をプロセス契約（protocol.md）§7に書き足す — 不採用: 共有コアはプロジェクトに依存しない文面に保ち、anet固有の決まりはレジストリの読み替えに置く（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§3.2・§8）。
- 課題の仕組みのファイルを置いた版のまま持ち、プロセス契約の節とanetの値をレジストリの読み替えで当てる — 不採用: skillが合わない節を指したまま残り、skillと読み替え表を行き来して読むことになる。足す欄も中立の語に縛られる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D2・§8）。
- 台帳を監査の出力用に残し、選んだものだけissueへ上げる — 不採用: 置き場が2つに分かれる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§8）。
- 監査は候補を出すだけにし、開発者が選んで起票する — 不採用: housekeepingの中で選ぶ問いで止まり、定期の監査が回らない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D17・§8）。
- 工程の最後に「暫定RFDを新規」の区分を残す — 不採用: 工程末に残った件がissueと999に分かれ、入口でRFD案件かの見立てが要る（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D6・§8）。
- 同じ話題のissueとRFDの置き場を1つにし、RFDを書いたらissueを「移管」で閉じる — 不採用: RFDの優先度と作業順を番号でしか持てない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D9・§8）。
- issueから起こしたRFDだけissueを残して状態を揃える — 不採用: ユーザーが起こしたRFDが仕事の一覧から欠ける（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D9・§8）。
- 分類をscopeの先頭に機能カテゴリのkeyを書く決まりで持つ — 不採用: 自由記述の欄に機械が読む決まりを重ねるので壊れやすく、性質で絞れない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D5・§8）。
- issueをRFDにする出口の別skillを作る、束ねる提案を持たない — 不採用: 別skillは一覧の並べ方と束ね方の写しになり、提案を持たないと既定5件の提案が無くなる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D11・D12・§8）。
- issueのareaを1つの値にする — 不採用: 2つの機能カテゴリにまたがる課題が、主でない側のトピック別まとめと絞り込みから漏れる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§6の3・§8）。
- 台帳へ積む入口専用のskill（anet-record-finding） — 不採用: anet-create-issueが持つ（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D2・§8）。
- registry.py validateのF番号の重複検査 — 不採用: issueの番号は日付と乱数で、ブランチをまたいでも重ならない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§8）。
- 9xxのRFDをすべて900からの連番へ振り直す — 不採用: 使われた番号を再び使い、過去の記録の番号が別のRFDを指す（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D13・§8）。
- 今あるdone/・frozen/・dropped/のRFDを直下へ戻す — 不採用: 123ファイル・1,049個のリンクを直すことになる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D14・§8）。
- RFDの実装済みを、番号をスコープに持つコミットで拾う — 不採用: RFDの工程でこの場で直したコミットや起草のコミットも拾い、誤る。RFDのissueのAIの判定（実装済み）で拾う（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D22・§8）。
- issueの一覧の作り込み（依存のツリー、スプレッドシート、見やすいHTML、anet-list-issuesへの機能の足し方） — 先送り: 見せ方は別の関心で、試作で見比べないと決めにくい。再開条件: 最小の一覧が動いたとき（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§3.2・§8）。
- RFDの起票をanet-housekeepingの候補にする — 不採用: 起票にはグリルの質疑が要り、了承後は質問しない約束と合わない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§3.2・§8）。
- GitHub Issueを課題の置き場にする — 不採用: エージェントがrepoの中を検索して読む流れの外にあり、投稿のたびに外部への書き込みになる（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§3.2・§8）。
- 索引の課題を残し、typeだけ仕事の種類にする — 不採用: 索引の課題69件のうち61件はそのRFDのただ1件の仕事の課題で、窓口を分けると同じ仕事が2行になる（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§2.3・§7）。
- 課題に複数のRFDを書ける（N:M） — 不採用: 課題から導くRFDの実装済みが、ほかのRFDの進み具合を待つ（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§4 D2・§7）。
- RFDのファイルに状態を書く — 不採用: 状態の置き場が2つになり食い違う（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§7）。
- 課題の大まかな分類をareaから導く、またはtagsに人が書く — 不採用: 導く形はObsidianで式を書かないと絞れず課題ごとに直せない。tagsは書き忘れと表記のぶれが起き、areaと同じ軸を2か所で持つ（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§4 D6・§7）。
- 「実装済み」をRFDの課題1件に付ける — 不採用: 1つの判定の欄がRFD全体の完了と課題の残りの2つの意味を兼ね、監査の確かめ直しが上書きする（出典: [ADR 0069](../../../adr/0069-issues-point-to-prds-n-to-1-and-prd-completion-is-derived.md)、Considered Options；[RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§7）。
- 課題の無いRFDを認める — 不採用: そのRFDが一覧に出ず、状態をどこにも持たない（出典: [ADR 0069](../../../adr/0069-issues-point-to-prds-n-to-1-and-prd-completion-is-derived.md)、Considered Options；[RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§7）。
- INDEXにRFD単位のまとめの表を出す — 先送り: 一覧の見せ方は別の関心で、RFD0187が扱う。再開条件: RFD0187の再グリル（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§7）。
- コミットの準備で出荷設定の検査のテスト（`[shipped_config]`）を流す形 — 不採用: 使わない定義の誤りは、使う Run の構築時に必ず止まるので害の経路が無く、テストの実行体が古いときの扱いという別の不確かさを持ち込む（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、D13・§8）。
- 止まるテストの中だけでMKLDNNを切る形 — 不採用: 切り替えを通らずにCPUでConvを組むテストが、Catch2の既定のランダム順で止まる仕組みが残る（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§4 D1・§7）。
- 本番の初期化でDebugビルドのときだけMKLDNNを切る形 — 範囲外: 本番のRunnerに触り、InitNNを呼ぶ前にConvを組むテストは守られない。再開条件: Debug版のRunnerをCPUでConvのNNと回す必要が出たとき（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§3.2・§7）。
- テストの実行順を宣言順に固定する形 — 不採用: 単独やタグを指定した実行は直らない（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§3.2・§7）。
- テストの実行体でCPUのスレッド数を1にしてoneDNNの経路を残す形 — 不採用: 残す利点のoneDNNの経路のテストは非ゴールで、CPUのテストがすべて1スレッドになる（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§3.2・§7）。
- NNを組まないテストの実行体（Envの5本、RunnerのGUIのテスト）のmainでもMKLDNNを切る形 — 不採用: NNを組まない。再開条件: CPUでNNを組むテストをそれらの実行体に足すとき（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§4 D3・§7）。
- 9xxのRFDを振り直したあと、9xxを使われた番号として飛ばし続ける（退役） — 不採用: 番号の並びが900台に届いたときに予約の帯が残り、規約にも9xxの例外が要る（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D3・§8）。
- 9xxのRFDを振り直したあとの900台の扱いを、番号が890に届いたときに4桁の形と一緒に決める（先送り） — 不採用: 規約が暗に9xxを予約し続ける。得るのは100個（今の速さで3〜4か月）だけという反対を聞いたうえで、予約の帯を残さない形を保った（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D3・§8）。
- 9xxのRFDの振り直しでリンクとファイル名だけを直し、番号だけの表記を残す — 不採用: 今使っている文書に番号の食い違いが500か所を超えて残る（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D4・§8）。
- 改名したRFDを指すADRのリンクを、先頭の注記だけで済ませるか切れたまま残す — 不採用: リンク切れが検査に毎回混ざり、次の改名・移動でも同じ食い違いに当たる（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D6・§8）。
- RFDの旧い番号と新しい番号の対応表のファイルを置き、道具はそれを読む — 不採用: 置き場が増え、RFDを開いても旧い番号が分からない（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D7・§8）。
- 番号が1000に届いたときの4桁の形 — 先送り: 別の関心。再開条件: 番号が990に届いたとき（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D15・§8）。
- .libをsrcの下のlibフォルダやout/libに出す形 — 不採用: 前者はsrcにビルドの出力が入り、どちらも.libのパスを人が使う場面が無い（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.3）。
- テスト用の口を、別のライブラリのフォルダや、基盤の中の3つ目のフォルダにする形 — 不採用: 前者は別のフォルダのsrcを読む箇所が残り、後者はライブラリの形が3つになる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.3）。
- 組み合わせのテストをsrc/tests/やRunnerのテストに置く形 — 不採用: テストは各フォルダの中という形から外れるか、Runner自身のテストと別物が混ざる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.3）。
- 一方の道具だけを apps の下へ移し、置き場を2か所に分ける形 — 不採用: 探す場所が2つ残る（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.3）。
- ソース配置の受入の検査をCIに載せること — 範囲外: CIの整備のRFDが扱う。再開条件: CIの整備のRFD（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D25・§7）。
- グリルの前提を全部、最初に1つの応答で一覧にする形 — 不採用: 論点が多いと読み流され、問いでもう一度言い直して二重になる（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D2・§9）。
- グリルの前提を問いごとに添えるだけにする形 — 不採用: 全体に効く前提が最初の問いまで欠けたまま進む（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D2・§9）。
- 共通の前提を、足す仕組みの確認のあとの別の応答で示して確かめる形 — 不採用: 何も無いときの返事が承認だけの往復になり、改訂では前提の画面が2つ並ぶ（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D2・§9）。
- 前提の理解を、前提ごとの申告、開発者自身の言葉での要約、AIの確認の問いで確かめる形 — 不採用: 質問欄に収まらないか、毎回、自由記述の答え（中央値4.4分）か複数の往復を足す（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D3・§9）。
- 前提が欠けたら常にグリルを止めて暫定のRFDにする形 — 不採用: 小さな欠けでも止まり、それまでの決定が暫定の既定に下がって開き直しになる（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D4・§9）。
- 欠けた前提を今のまま結果ごとの分かれ方だけで決める形 — 不採用: 全体に効く前提が欠けたままグリル全体が進む（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D4・§9）。
- グリルの前提をRFDの既存の節（現状・規約と過去の判断）へ分けて書く形 — 不採用: 書き漏れを会話を知らないレビューで見つけにくく、確かめを飛ばした記録が散らばる（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D5・§9）。
- 暫定の起票で、前提の表に加えて前提をそろえる段まで書く形 — 不採用: 開発者の選択（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D6・§9）。
- 前提の段と、前提をそろえるための停止を、プロセス契約に中立の文面で足す形 — 先送り: 手順を試しておらず、anetの外のプロジェクトの工程にまで入る。再開条件: anetで手順を試し、開発者が中立の文面に上げてよいと判断したとき（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D7・§9）。
- 前提の表の検査を、観点29の確認内容を広げて済ませる形 — 不採用: 表そのものが無くても見つからない（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D8・§9）。
- 共通の前提の各行に、効く論点と、違うと推奨がどう変わるかを添える形 — 不採用: goal anchorの時点では論点が決まっていないことがあり、誤りやすい（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D30・§9）。
- 実装の入口でレビューを受けるRFDに、前提をそろえるためにグリルを止めたRFDを足す形 — 範囲外: 課題が範囲をanet-create-rfdに限っている。再開条件: 未決表のU1を起票し、その課題を扱うとき（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§1.3 NG3・§9・§10）。
- グリルの手順の試走（実装のあとの最初のグリル1本）を受入に入れる形 — 不採用: 実装の完了が次のグリルを待つ（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§6.1 D32・§9）。
- 会話のまとめページの決まりを skill だけに置く形 — 不採用: 自動で作るのが、skill の説明文に AI が気づくかどうかに頼る（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D5・§13）。
- 会話のまとめページの決まりを AGENTS.md だけに置く形 — 不採用: 毎回読む AGENTS.md が手順で数千バイト増え、細則を外に置く方針と逆向きで、頼む入口も無い（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D5・§13）。
- まとめページの場面ごとの指針を skill のフォルダに置く形 — 不採用: skill の本体ではないものを .agents と .claude の 2 か所にコピーすることになる（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D6）。
- まとめページの場面ごとの指針を registry.md に置く形 — 不採用: 成果物の対応表に別の関心が混ざり、レビュー役にも毎回読ませる（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D6）。
- まとめページの目印を一覧ファイル 1 つにする形 — 不採用: 並行する会話の書き込みがぶつかり、終わった行を消す決まりも要る（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D17）。
- まとめページの URL を課題や RFD に書く形 — 不採用: 公開リポジトリに非公開ページの URL を残す（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D14・§13）。
- Codex のまとめページを、スレッドの中で Markdown を見せる形や ChatGPT Space の Page にする形 — 不採用: 中身が Markdown になり、Claude Code の HTML と型を 2 つ持つ（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D2）。
- まとめページを主題ごとに 1 枚にする形 — 不採用: 1 つの会話で主題を行き来する長い会話で、行き来のたびに作り直すか、URL が複数できる（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D25・§13）。
- まとめページのひな形を置かない形、場面ごとに置く形 — 不採用: 前者はページごとに見た目が戻りうり、後者は直すとき複数のひな形がずれうる（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D26・§13）。
- 文書の呼び名をSPECにする — 不採用: Spec Kit・Kiroのspecは作り方を書かない要求、OpenSpecのspecは今の仕様で似て非なり、語の一部としての衝突が1万か所を超え、用語集のSpecとも逆向き（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§5.3・§6 D1）。
- 文書の呼び名をRFC・ORDER・ECO・CRにする — 不採用: RFCは一般の語、ORDERは文字数とanetでの順序の意味、ECOはソフトウェアで通じにくく変更を避ける響き、CRは改行のCRと紛れて検索できない（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§5.3・§6 D1）。
- 呼び名を改めるとき、直下の文書のうち課題が開いているものだけ本文を直す — 不採用: 開発者の選択で、実装が済んだ文書も今の名前にそろえた（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D3）。
- 文書の改名と本文の語の置き換えを1回のコミットにまとめる — 不採用: 番号の0埋めで似ている度合いが下がり、131が50%の境目に近く、skill・検証資材の11組がgitに改名と見られない（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§5.5・§6 D4）。
- 道具が件名の記号を切り替えの日で読み分け、旧い記号を新しく書いたら知らせる — 不採用: 旧い名前の番人になり、番号の値を変えないので旧い番号と新しい番号は紛れない（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D9・D17）。
- .scratchの下のパスと各機の手元のフォルダを全部新しい名前にする — 不採用: 各機で手作業が要り、過去の記録の中のパスが無いフォルダを指す（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D5）。
- 要約のあとの読み直しの文で、会話で起動したskillをhookが覚えて名指す形 — 不採用: 工程の終わりをhookが知らず古い記録で違う手順へ誘いうり、CodexでAIが自分で開いたskillは拾えない（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D4・§13）。
- 要約のあとにhookが会話記録から最後に起動したskillを引く形 — 不採用: 会話記録の形はどちらの面も公開の文書に無く、版が上がると黙って壊れうる（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D4・§13）。
- まとめページの目印に会話のIDを足し、要約のあとのhookがその会話のページだけを名指す形 — 不採用: AIが自分の会話のIDを知る手段が面で違い、新しい会話で続けると書き換えが要る（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D6・§13）。
- 要約のあと、hookは候補を示さずAIがまとめページを自分で探す形 — 不採用: 要約にページの名前が残らないと気づかず、Codexの要約は中身を確かめられない（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D6・§13）。
- PreCompactのhookで、工程・段・次の手順を要約に残すよう頼む形 — 不採用: Codexでは要約に入らず、面によって決まりが分かれる（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§5.3・§6 D11）。
- PostCompactのhookで読み直しの文を差し込む形 — 不採用: どちらの面も文を文脈に足せない（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§5.3・§6 D11）。
- 長いskillを分けて、要約のあとに終盤の段まで戻るようにする形 — 範囲外: skillの書き方と分量の見直しは別の関心（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D12・§7 U2）。
- hookを使わず、CLAUDE.md・AGENTS.mdに要約のあとの読み直しの決まりを書くだけの形 — 不採用: Claude Codeでは要約のあとにAGENTS.mdの本文が戻らず、要約の直後に目に入る位置に文が来ず、まとめページの候補も出せない（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D9・§13）。
- 要約の直後は今いる段だけを読ませ、段を移るたびにその段を読ませる形 — 不採用: 後の段は文脈に残る指示が守られるかに頼り、要約の直後に中身を読んでおくほうが抜けの原因に直接効く（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D10・§13）。
- wikiに資料ごとのサマリのページを作らず、道具が作る逆引きの索引（材料1本1行）を足す形 — 不採用: 資料と1対1のページと、複数の資料を束ねるページ、という分け方が分かりやすく、本家・紹介記事と違う形に切る判断材料がまだ無い（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D1・§13）。
- wikiの概念のページを今の4フォルダのままにする形、知見の側を分けない形 — 不採用: 現象と測り方の軸が見えない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D3・§13）。
- wikiの概念のページの種類を、フォルダではなく、ページの冒頭の1行と目録の見出しで持つ形 — 不採用: 種類の書き忘れと食い違いが起きうる（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D4・§13）。
- wikiに、横断的知見だけのページやフォルダを作る形 — 不採用: 概念のページそのものが、その置き場である（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D5・§13）。
- 知見のページの「分かっていること」を、読み取りを見出しにして、事実をその下に並べる形 — 不採用: 今の531項目を組み直す手間がある（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D5・§13）。
- 確かめていない見立てを、現象のページにだけ書く形、「分かっていないこと」に書く形 — 不採用: 前者は小さな見立てのたびにページが増え、後者は問いと見立てが混ざる（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D6・§13）。
- wikiの取り込みで、判断に使う主張だけを載せる形、数で抑える形 — 不採用: 漏れなく載せる形を採り、ページが長くなる不利益は受け入れた（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D7・§13）。
- 1つの主張を、当たる知見のページの全部に全文で書く形、主の1ページにだけ書く形 — 不採用: 前者は写しの数だけ長くなり、後者は題材のページだけを読んだ人が手法の結果に気づけない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D3・§13）。
- wikiの取り込みのたびに新しい見立てを作る形、AIは見立てを作らない形 — 不採用: 前者は量に比例して重くなり、後者は開発者が述べていない切り口が出ない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D8・§13）。
- 外の事例の全項目に、anetの実測との対応の印を付ける形 — 不採用: 対応は横断的知見に書くので、同じことを2か所で保つことになる（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D13・§13）。
- 質疑の答えを、問いごとのページ（問いの記録）として正本の新しい種類にする形 — 不採用: 実験記録への追記と報告で受けられる（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D10・§13）。
- 会話からwikiを引く・書く手順をskillに置かず、AGENTS.mdと規約に書く形、取り込みのskillに「会話から書く」を足す形 — 不採用: 前者はAGENTS.mdが長くなり、後者は取り込みの受け持ちが2つになる（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D10・§13）。
- サーベイの章見出しの索引を作る形 — 不採用: 試しで、その場の検索と同じ行しか返さなかった（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D17・§13）。
- wikiの組み直しの初回の取り込み直しを、実験記録と報告の94本まで、または構造だけにする形 — 不採用: 全部の材料（408本）を取り込み直す形を採り、使用量の不利益は受け入れた（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D15・§13）。
- wikiの道具の`scan`の`eligible`に、サマリの長さの検査を入れる形 — 不採用: 直さない限り点検が回り続ける（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6.2 S27・§13）。
- wikiの組み直しの成功を、数の指標だけで見る形 — 不採用: 初回の取り込み直しで必ず増えるので、仮説が崩れたことが分からない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6.2 S30・§13）。
- wikiの見立てを、点検がページの中を比べて作る分と、開発者の発言から起こす分だけにする形（過去の質問を起点にしない） — 不採用: 試しで、開発者が聞いた問いの全部に答えた見立ては12問中1問だった（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D19・§13）。
- wikiの点検で見立てを作るのをやめ、質問だけを起点にする形 — 不採用: 聞かれていない切り口が出ない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D19・§13）。
- wikiの組み直しの終わり方の線を、これからの全部の質問の「答えがある」の割合と、実装前の25%とで引く形 — 不採用: 易しい質問が混じることと、見立ても数えることで二重に緩み、仮説が崩れても分からない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6.2 S36・§13）。
- 質問のたびの記録をやめ、期間のあとに会話の記録から質問を抜いて判定する形 — 不採用: その質問がきっかけで書かれた項目まで「答えがある」に数えてしまう（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6.2 S35・§13）。
- wikiの節・種類・基準（横断的知見と見立ての節、知見の4種とフォルダ、サマリ、漏れなく載せる基準、「今の結論」の長さ）のどれかを戻す形 — 不採用: 問いの指標が増えなかった原因は何を起点に書くかで、戻す理由になる事実が出ていない（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6 D21・§13）。
- 過去の質問に答えるとき、その質問をした会話のAIの答えを手がかりとして読む形 — 不採用: 過去の答えの誤りを、手がかりごと引き継ぐおそれがある（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§6.2 S39・§13）。
- wikiの点検の見立てに、過去の問いの型を当てる形 — 先送り: 効くかを試していない。再開条件: ステージ4の最初の点検の前の試しで、型を当てた見立てのほうが、指標に選ばれなかった問いに多く当たったとき（出典: [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md)、§7 U23）。
- 作業の中で分かったことの正本を、`docs/` の下の新しい置き場にする形 — 不採用: `docs/` の下は GitHub Pages で配信する公開文書である（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D1・§13）。
- 作業の中で分かったことを `reports/` 直下に混ぜ、ファイル名か索引の見出しで分ける形 — 不採用: 流れの違う記録が混ざり、何の記録か分からなくなる（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D1・§13）。
- `reports/` の下を、出どころ（外から得たか、中で分かったか）で分け、外から得たものを全部 `survey/` に置く形 — 不採用: `survey/` は survey スキルの出力の置き場にする（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D1・D3・D4・§13）。
- 作業の中で調べた外の事例を、RFD づくりでは RFD の本文だけに書く形 — 不採用: 書く先が RFD づくりの中と外で分かれ、トピック別まとめの「外の事例」に入らない（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D3・§13）。
- survey と paper-details の出力を `reports/` 直下に書かせ、取り込みの前に AI が移す形 — 不採用: 移す判断が取り込みに混ざり、作った skill をファイルから決められないものがある（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D5・§13）。
- 汎用の skill の出力先の決まりを、skill の側で直す形 — 範囲外: このリポジトリの外にある（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§1.3・§13）。
- ハーネスの知見を今の 4 種で分け、目録に「ハーネス」の小見出しを置く形 — 不採用: 開発者の選択（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D6・§13）。
- ハーネスの知見を 311 のトピック別まとめだけに載せる形 — 不採用: 効き目と実測を書く節が無い（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D6・§13）。
- 311 の範囲を広げない形、`.claude/skills/` の写しも範囲に入れる形 — 不採用: 前者は開発者の選択、後者はページが長くなるだけ（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D7・§6.2 S13・§13）。
- 課題の rfd 欄を、保管庫の根からのパス、または RFD0203 と同じパス＋拡張子＋表示名にする形 — 不採用: Obsidian で選び直すと名前だけが書かれる見込みで、決まりと違う形が混ざる（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D8・§13）。
- 課題の rfd 欄を今のままにし、前提だけを書き直す形 — 不採用: 文書に無い選び方に頼り続ける（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D8・§13）。
- 移動でリンクのパスだけが変わった材料を、新しい記録の種別で取り込み済みにする形 — 不採用: 開発者の選択（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D9・§13）。
- 今の `reports/` 直下の報告を直下に残し、これから作るものだけをフォルダに分ける形 — 不採用: 「直下に報告を置かない」と食い違う（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D1・D9・§13）。
- Optuna の storage を全 workspace 共通のデータベースにする — 不採用: Run 群・設定を移動したときに対応する探索履歴だけが外に残る（出典: [ADR 0021](../../../adr/0021-run-classification-by-workspace-folder.md)、Considered Options）。
- MLflow の DB を利用者全体で共有する — 不採用: workspace を退避または削除しても DB の分類データが残り、Run 群と一緒に扱えない（出典: [ADR 0022](../../../adr/0022-mlflow-database-lives-with-workspace-runs.md)、Considered Options）。
- メトリクスの座標系を解析ツールが設定とイベント名から再導出する — 不採用: Runner の C++ 側の規則を Python 側に重ねて持ち、実行時に決まったカウンターとずれうる（出典: [ADR 0029](../../../adr/0029-analysis-metadata-emitted-by-runner.md)、Considered Options）。
- プロセス契約を anet 専用に書き換えた形で持つ — 不採用: 他プロジェクトで使う契約との差が広がり、現場で見つけた改善を持ち寄りにくくなる（出典: [ADR 0049](../../../adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md)、Considered Options）。
- ソース側の設定をビルドで実行先へ複写する — 不採用: 設定変更を直接試すたびに複写が必要になり、開発と実行で配置が分かれる（出典: [ADR 0078](../../../adr/0078-top-level-layout-separates-build-inputs-runtime-layout-and-runtime-data.md)、Considered Options）。
- 系統のテストから基盤ライブラリの src/ を直接参照する — 不採用: 同じリポジトリに内部ヘッダがあることに依存し、製品が守るライブラリ境界をテストが迂回する（出典: [ADR 0080](../../../adr/0080-tests-read-own-library-internals-and-reach-other-libraries-through-public-headers-and-test-support.md)、Considered Options）。
- 旧名称 PRD を保ち、用語集だけに注意書きを加える — 不採用: ファイル名や skill 名、コミット件名、テストのタグを読む場面に名称の取り違えが残る（出典: [ADR 0093](../../../adr/0093-document-term-rfd-and-four-digit-numbers.md)、Considered Options）。
- 課題一覧を試した際、`docs/` 全体を Obsidian の保管庫にする形を見送った。Doxygen の生成物だけで当時17,190ファイル、143 MBあり、課題を表示するのに不要な索引を作るため、試用の範囲を `docs/management` に絞った（出典: [RFD0187](../../../memo/0187_issue_list_views_10rfd.md)、§8.10「画面（Obsidian Bases の試用と Redmine との比較）」）。
- 観測履歴アッセイの全条件を通常の ReplayBuffer テストに混ぜる形 — 不採用: 通常のタグ指定でも非表示テストが走り、日常の検証に全条件の費用がかかる（出典: [RFD0078](../../../memo/done/0078_replay_frame_history_integrity_10rfd.md)、確定事項の D5）
- ハーネスの動線を一度だけ図にして手で追随させる形 — 不採用: 参照先やスキルが変わると、古い経路が図に残る（出典: [RFD0080](../../../memo/done/0080_harness_map_10rfd.md)、Context「一度きりの図では足りない」）
- プロジェクト固有のファイル名や検査を共通の作業契約に埋め込む形 — 不採用: 他のリポジトリに同じ契約を持ち出すと固有の前提が混ざる（出典: [RFD0087](../../../memo/done/0087_review_agent_quality_viewpoints_10rfd.md)、§1.4・§5）
- 診断用のキーの改名に合わせて設定の固定入力と期待値を再採取する形 — 不採用: 設定の解決契約は同じで、過去入力を保ったまま現用設定を別に比較できる（出典: [RFD0093](../../../memo/done/0093_attention_entropy_diagnostics_10rfd.md)、§9・§10）
- 簡素化のチェックを自動化し、別ファイルに切り出す形 — 先送り: まずはスキル本文で手順を運用する。再開条件: 手順が肥大し、分離の必要が出たとき（出典: [RFD0058](../../../memo/done/0058_grill_simplification_pass_10rfd.md)、§6）。
- 組み込みの housekeeping の候補も、使う側の候補と同じ行の形のファイルへ移し、前提条件をコマンドにそろえる形 — 不採用: 置き場が skill のフォルダなら 2 か所の写しになり、`reports/` なら使う側のルートから anet-lab の中を読む決まりが要る（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§4 D1）。
- 使う側の候補の行に、コマンドを直接起動する行を許す形 — 不採用: 書き込み先と了承後は質問しない約束を、skill を通さずに守らせる決まりが要る（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§4 D2）。
- 使う側の候補の行に、どの組み込みの候補の前に置くかを書く形 — 不採用: 組み込みの候補の名前が使う側との約束になり、名前を変えると使う側の行が壊れる（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§4 D6）。
- 使う側の候補の行の検査と前提条件のコマンドの起動を、housekeeping を回す AI が SKILL の文に従って行う形 — 不採用: AI が持つのはシェルの道具だけで、シェルを通さない起動、打ち切り、終了値の取り方が Claude Code と Codex で揃わず、値の誤りを読み落としうる。使う側も `reports/tools/` を anet-lab へのリンクで持つので、道具に届く（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§4 D15）。

## 変えるときの条件

- 試験用の少量の入力で、出力形式・失敗時の状態・Reload 後の内容をそれぞれ確かめる（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§6・§7）。
一般の条件は[リファクタリング観点](../../../quality/refactor.md)の「ガードレール」、テストの充足は[定点統計](../../../../reports/stats/trend.md)の「テスト充足」を見る。

- workspaceの箱を移動・削除・退避しても、Run・cache・Optuna履歴・基底configが一体で移動する自己完結性を保つ（出典: [RFD0046](../../../memo/done/0046_workspace_10rfd.md)、§1の不変条件）。
- inspect_runのstreaming・1 pass・128点上限をfocused testで確かめる（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、§9・§10）。
- inspect_runで128点以下は全点を保持し、間引く場合も先頭・末尾と決定性を保つ（出典: [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md)、§9）。
- issueの分類をstatsと共有する変更では、statsのカテゴリ集計が変わらないことを確かめる（出典: [RFD0095](../../../memo/done/0095_llm_wiki_10rfd.md)、§4.7の台帳のツール・受入15）。
- リリースの組み立てを移すときは、実行用zipの中身（ファイルのentryのパスの一覧）を変えない。移行の直前のコミットで旧workflowのドライランを回したartifactと、新しい入口で作ったzipの一覧を比べる（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§3のG2・§7の受入3）。
- リリースの構成を足しても、日常のDebug・Release構成の出力先と出力物を変えない。前後でexe・DLL・静的ライブラリのファイル名の一覧を比べる（出典: [0185_release_packaging_cmake](../../../memo/0185_release_packaging_cmake_10rfd.md)、§4 D2・§7の受入1）。
- housekeepingに候補を足しても、reports/housekeeping/runs.jsonlの既存の行は書き換えない（出典: [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md)、§5.5）。
- 過去のRFD（done/・frozen/・dropped/）・実装記録・ADRの本文は書き換えない。999の振り直しでは、ファイル名を指すパスの表記だけを直す（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§5.9・§5.12）。参照先のRFDの改名・移動に合わせてMarkdownのリンクのパスだけを直すことと、先頭へ注記を足すことは、書き換えに当たらない（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D6）。
- RFDの番号は、一度使ったものを二度と使わない（コミットの件名・CHANGELOG・ADR・実験記録が番号でRFDを指すため）（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D13）。9xxの振り直しはこの例外で、振り直しの日（振り直しの行の日付）以前の9xxの使用を数えない（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§4 D3）。
- RFDを改名するときは、改名と表記の直しを1回のコミットにまとめ、ステージしたあとの`git diff --cached -M`で改名（`R`）として見分けられることを確かめる。定点統計の起票の月は`git log --follow`で取るため（出典: [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md)、§2の15・§4 D14・§6のA12）。
- 課題の仕組みのファイルは共有コアに含めず、anetのskillと文書として持つ。プロセス契約の節とanetの値はskillに直接書き、レジストリの読み替えで当てない（出典: [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md)、§4 D2・D4・D5）。
- 共有コアの文面はskill・エージェント・アダプタの名前以外をプロジェクトに依存させず、anet固有のことはレジストリと観点に置く（出典: [ADR 0049](../../../adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md)、冒頭の2026-11-02注記）。
- 新しい設定が既定のときは、着手前に保存した実行体・設定を使い、スキップ無効と既存の有効構成のmetrics checksumを一致させる。古い設定と新しい実行体を組み合わせる比較を保つ（出典: [RFD0103](../../../memo/done/0103_temporl_reference_alignment_10rfd.md)、§4 D14・§5.7・§7の受入1）。
- 基盤テストの実行体でMKLDNNを切るのは実行体の開始時の1か所にし、テストの中で切らない。テストの開始時に切れていることを見張りのテストで確かめ、Release（assertが出ない）でも切り替えの消失に気づけるようにする（出典: [RFD0124](../../../memo/0124_test_process_mkldnn_off_10rfd.md)、§4 D1・D5・§6のA4）。
- テスト用の口の中身は、組み立ての補助と読むだけの口に限り、製品の処理を置かない。anet/test/の下のヘッダはガードを持ち、製品のコードは読まない（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D13・§6 のS3-3）。
- リリースのzipの中のパスを変えるときは、着手前の一覧と比べて、決めた差だけであることを確かめる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§6 のS1-4・S4-4）。
- RFDのグリルの手順を変えるときは、理解を深める往復（説明や具体例を求める返答と、その答え）を減らす対象にしない。前提の確かめと前提をそろえる段は、開発者が指定すれば飛ばせる形を保つ（出典: [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md)、§1.3 NG1・§6.1 D1）。
- wiki_support.pyのmapsは、すべての入力と目印の検証が済むまで出力せず、区画の外とwikiの作業の記録を保つ（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- INDEXとトピック別まとめの課題の表は位置の番号の列を持たず、1件の増減や並べ替えでほかの行を書き換えない。stage_issue_memos.pyは、読めない課題が1件でもあれば何も載せず、作業ツリーとほかの欄・本文を変えない（出典: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md)、§7.4）。
- 会話のまとめページは見返し用の写しに保ち、決定の正本（RFD・実験記録・課題）にしない（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§1.3）。
- まとめページの決まりは、Claude Code と Codex で同じ決まりと同じ中身の型を使い、違うのは出し方だけに保つ（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D3）。
- skill の本体ではないもの（まとめページの共通の型と場面ごとの指針）を、.agents と .claude の 2 か所にコピーしない（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D6）。
- 追跡するファイルに、まとめページの非公開ページの URL を書かない（出典: [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md)、§6 D14・§10 A8）。
- 文書の番号の値は変えない。桁の形を変えるときは0を足すだけにし、旧い番号と新しい番号を値で同じ文書に当てる（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§1.3・§6 D8・D17）。
- 文書を改名するときは、改名したファイルがgitに改名と見られることを`git diff --cached -M --name-status`と`git log -M`で確かめ、全文書の`git log --follow --diff-filter=A`の最も古い日が改名の前後で一致し、定点統計の文書ごとの移した日・月ごとのdone・frozen・droppedの数・doneのリードタイムが、保管場所の中で改名された文書の移した日を最初に保管場所へ入った日に直した値と一致することを確かめる。本文の語の置き換えで似ている度合いが下がるときは、改名とリンクのパスの直しと動作に効く行の直しを先のコミットに、残りの語の置き換えを後のコミットに分けてよい（RFD0131の「1回のコミット」の理由は、この分け方でも満たす）（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§5.5・§6 D4・D25・§9.6・§10.2 A11）。
- エージェントのhookは、入力が読めないなどで失敗したら何も出さず、要約と作業を止めない（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D3）。
- 要約のあとの読み直しの文と、まとめページのskillの新しい会話での読み方は、同じ要点（進行状況と案と論点の一覧の節だけを読む、ページは写し、食い違えば正本で確かめる）を持つ。どちらかを変えるときは両方を直し、hookのテストで要点の語を確かめる（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D8）。
- 要約のあとの読み直しの文と、AGENTS.mdの読み直しの決まりの1行は、同じ要点（skillを今いる段から最後まで、作業記録、まとめページは手がかり）を持つ。どちらかを変えるときは両方を直す（出典: [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md)、§6 D9）。
- 報告やサマリを移す・改名するときは、今使っている文書の旧いパスはリンクの丸括弧の外も直し、過去の記録（保管場所の RFD と実装記録、実験記録）は丸括弧の中だけを直し、wiki の作業の記録の過去の行は直さない。旧い置き場や旧い名前を読み替える仕組みは足さない（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§6.1 D18・§9.6）。
- 報告を移すときは、移す前の中身の旧いパスを新しいパスに置き換え、移す前後の中身から Markdown のリンクの丸括弧の中身を取り除いて比べ、ほかが変わっていないことを確かめる（出典: [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md)、§10 A2）。
- メトリクス原本だけを渡したときにも、記録した系列の座標系を解析できることを保つ。定義のない過去の Run とは区別する（出典: [ADR 0029](../../../adr/0029-analysis-metadata-emitted-by-runner.md)、Consequences）。
- 課題と RFD の対応を移すときは、その RFD で直す課題だけを `rfd` に結び、関係するだけの RFD は `docs` に残す。範囲外に改訂した仕事を `rfd` に残すと、次版や見送りになった課題が実装済みの判定を妨げる（出典: [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md)、§4 D2・D11、§5.2）。
- アッセイの変更では、通常のテストに全条件が混ざらず、条件別の失敗と未実行を判別できることを確かめる（出典: [RFD0078](../../../memo/done/0078_replay_frame_history_integrity_10rfd.md)、§7.2・§7.4）
- 動線マップの公開版は機構を示し、個人環境の実体は個人版に置く。両方を同じ checkout から生成し、個人版に公開版のノードが揃うことを確かめる（出典: [RFD0080](../../../memo/done/0080_harness_map_10rfd.md)、確定事項・実装契約）
- 旧 Run の保存設定で再実行する場合は、当時の設定に無い現行の必須の NN 実行設定を確認する（出典: [RFD0084](../../../memo/done/0084_noisynet_10rfd.md)、§11.1）
- レビューの共通手順を変えるときは、両エージェントが同じ観点を引けることと、リポジトリ固有の参照先をレジストリから引けることを確かめる（出典: [RFD0087](../../../memo/done/0087_review_agent_quality_viewpoints_10rfd.md)、§5・§6.1）
- 診断で共用する設定キーを移行するときは固定入力と期待値を保持し、現用設定の移行前後を別に比較する（出典: [RFD0093](../../../memo/done/0093_attention_entropy_diagnostics_10rfd.md)、§8・§10）
- 複数のグリル用スキルで共有する手順を変更するときは、対象スキルと Codex・Claude Code の各コピーに同じ内容を反映し、実地での発動順と裁定の記録を確かめる（出典: [RFD0058](../../../memo/done/0058_grill_simplification_pass_10rfd.md)、§4・§5）。
- 新しい WARN ではどの条件に当たるかを示し、関係する Env の正常な既定 Run で出ないことを確かめる。旧キーは汎用の未読キー検出で扱う（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§4 D2・§7）
- 設定の診断を追加するときは、値を読み取った置き場の完全キーを示す。読んでいない設定を完全キーで名指す経路を作らない（出典: [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md)、§6.2・§7）
- DropMerge と GridMaze は既存テストの期待値を保ち、移行した設定の値を照合する。（出典: [RFD0221](../../../memo/0221_atari_life_loss_penalty_10rfd.md)、§10）
- housekeeping の組み込みの候補を足すか名前を変えるときは、使う側の `candidates.json` の行と名前が重なると実行案の前に止まることを踏まえる。前提条件のコマンドの終了値は、0＝選ぶ、1＝選ばない、それ以外＝失敗の約束を保つ（出典: [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md)、§5.2・§5.3）。
- 検証スクリプトの起動引数を移すときも、過去の比較資料は当時の設定のまま残す（出典: [RFD0232](../../../memo/0232_per_is_weight_normalization_10rfd.md)、§7）。

## 外の事例

- 設計原則の適用を考える際は、欠陥を予測する指標の相関と変更の効果を分ける。クラスの大きさによる交絡の評価にも違いがある。（出典: [クラスの分け方と設計原則の根拠](../../../../reports/survey/class_design_principles_survey_2026-12-09.md)、§7、§12）

## 関係

- [ANET フレームワーク全体概要](../../../design/010_framework_overview.jp.md)。
- [ANET ドキュメント](../../../design/README.jp.md)。
- 設計: [アプリケーションとツール](../../../design/160_applications_and_tools.jp.md) §2.3・§3.3・§7.3・§7.4・§8。
- テストの置き場と出力の置き場: [ソース配置とライブラリの境界](../../../design/011_source_layout.jp.md)、「テスト」「出力の置き場」。
- ユーザーガイド: [開発環境構築ガイド](../../../design/040_development_environment.jp.md) §6・§7、[Run分析ガイド](../../../design/030_user_guide_analysis.jp.md) §1・§6。
- 含まれるアプリケーション: なし。

## ファイル

点検が作り直す。手で直さない。

- [commit_cue.py](../../../../.agents/hooks/commit_cue.py) / [commit_cue_test.py](../../../../.agents/hooks/commit_cue_test.py)
- [search_guard.py](../../../../.agents/hooks/search_guard.py) / [search_guard_test.py](../../../../.agents/hooks/search_guard_test.py)
- [README.md](../../../../.agents/skills/README.md)
- [SKILL.md](../../../../.agents/skills/anet-archify-atlas/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-archify-atlas/agents/openai.yaml)
- [atlas-contract.md](../../../../.agents/skills/anet-archify-atlas/references/atlas-contract.md)
- [SKILL.md](../../../../.agents/skills/anet-audit/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-audit/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-create-issue/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-create-issue/agents/openai.yaml)
- [ADR-FORMAT.md](../../../../.agents/skills/anet-create-rfd/ADR-FORMAT.md)
- [CONTEXT-FORMAT.md](../../../../.agents/skills/anet-create-rfd/CONTEXT-FORMAT.md)
- [OTHER-MODEL.md](../../../../.agents/skills/anet-create-rfd/OTHER-MODEL.md)
- [SKILL.md](../../../../.agents/skills/anet-create-rfd/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-create-rfd/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-harness-map/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-harness-map/agents/openai.yaml)
- [harness-map-contract.md](../../../../.agents/skills/anet-harness-map/references/harness-map-contract.md)
- [SKILL.md](../../../../.agents/skills/anet-housekeeping/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-housekeeping/agents/openai.yaml)
- [RFD-IMPLEMENTATION.md](../../../../.agents/skills/anet-impl-rfd/RFD-IMPLEMENTATION.md)
- [SKILL.md](../../../../.agents/skills/anet-impl-rfd/SKILL.md)
- [SKILL.md](../../../../.agents/skills/anet-improve/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-improve/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-ingest-wiki/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-ingest-wiki/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-lint-wiki/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-lint-wiki/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-list-issues/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-list-issues/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-merge-branch/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-merge-branch/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-prepare-commit-stage/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-prepare-commit-stage/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-prepare-commit/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-prepare-commit/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-query-wiki/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-query-wiki/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-review/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-review/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-stats/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-stats/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-summary-page/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-summary-page/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-survey-queue/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-survey-queue/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-translate-docs/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-translate-docs/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/anet-update-issue/SKILL.md)
- [openai.yaml](../../../../.agents/skills/anet-update-issue/agents/openai.yaml)
- [SKILL.md](../../../../.agents/skills/grill-me/SKILL.md)
- [SKILL.md](../../../../.agents/skills/handoff/SKILL.md)
- [DEEPENING.md](../../../../.agents/skills/improve-codebase-architecture/DEEPENING.md)
- [HTML-REPORT.md](../../../../.agents/skills/improve-codebase-architecture/HTML-REPORT.md)
- [INTERFACE-DESIGN.md](../../../../.agents/skills/improve-codebase-architecture/INTERFACE-DESIGN.md)
- [LANGUAGE.md](../../../../.agents/skills/improve-codebase-architecture/LANGUAGE.md)
- [SKILL.md](../../../../.agents/skills/improve-codebase-architecture/SKILL.md)
- [SKILL.md](../../../../.agents/skills/karpathy-guidelines/SKILL.md)
- [SKILL.md](../../../../.agents/skills/tdd/SKILL.md)
- [deep-modules.md](../../../../.agents/skills/tdd/deep-modules.md)
- [interface-design.md](../../../../.agents/skills/tdd/interface-design.md)
- [mocking.md](../../../../.agents/skills/tdd/mocking.md)
- [refactoring.md](../../../../.agents/skills/tdd/refactoring.md)
- [tests.md](../../../../.agents/skills/tdd/tests.md)
- [README.md](../../../../.agents/user-hooks/README.md)
- [session_title_cue.py](../../../../.agents/user-hooks/session_title_cue.py)
- [settings.example.json](../../../../.agents/user-hooks/settings.example.json)
- [anet-other-model.md](../../../../.claude/agents/anet-other-model.md)
- [anet-review-agent.md](../../../../.claude/agents/anet-review-agent.md)
- [settings.json](../../../../.claude/settings.json)
- [anet-review-agent.toml](../../../../.codex/agents/anet-review-agent.toml)
- [environment.toml](../../../../.codex/environments/environment.toml)
- [hooks.json](../../../../.codex/hooks.json)
- [push_review.py](../../../../.github/scripts/push_review.py)
- [gemini_ai_review.yml](../../../../.github/workflows/gemini_ai_review.yml)
- [pages.yml](../../../../.github/workflows/pages.yml)
- [release.yml](../../../../.github/workflows/release.yml)
- [windows-ci.yml](../../../../.github/workflows/windows-ci.yml)
- [AGENTS.md](../../../../AGENTS.md)
- [CLAUDE.md](../../../../CLAUDE.md)
- [.gitignore](../../../../apps/tools/.gitignore)
- [atari5.py](../../../../apps/tools/atari5.py) / [atari5_test.py](../../../../apps/tools/atari5_test.py)
- [batchrun_fatal_error_handling_test.ps1](../../../../apps/tools/batchrun_fatal_error_handling_test.ps1)
- [btr_to_metrics.py](../../../../apps/tools/btr_to_metrics.py) / [btr_to_metrics_test.py](../../../../apps/tools/btr_to_metrics_test.py)
- [compress_workspace_metrics.py](../../../../apps/tools/compress_workspace_metrics.py) / [compress_workspace_metrics_test.py](../../../../apps/tools/compress_workspace_metrics_test.py)
- [dropmerge_optuna.py](../../../../apps/tools/dropmerge_optuna.py)
- [inspect_run.py](../../../../apps/tools/inspect_run.py) / [inspect_run_test.py](../../../../apps/tools/inspect_run_test.py)
- [metrics_source.py](../../../../apps/tools/metrics_source.py) / [metrics_source_test.py](../../../../apps/tools/metrics_source_test.py)
- [metrics_viewer.py](../../../../apps/tools/metrics_viewer.py)
- [mlflow_bridge.py](../../../../apps/tools/mlflow_bridge.py) / [mlflow_bridge_test.py](../../../../apps/tools/mlflow_bridge_test.py)
- [optuna_common.py](../../../../apps/tools/optuna_common.py)
- [optuna_metrics_gzip_test.py](../../../../apps/tools/optuna_metrics_gzip_test.py)
- [optuna_workspace_test.py](../../../../apps/tools/optuna_workspace_test.py)
- [requirements.txt](../../../../apps/tools/requirements.txt)
- [resolve_workspace.bat](../../../../apps/tools/resolve_workspace.bat) / [resolve_workspace_test.ps1](../../../../apps/tools/resolve_workspace_test.ps1)
- [start_mlflow.bat](../../../../apps/tools/start_mlflow.bat)
- [start_tb.bat](../../../../apps/tools/start_tb.bat)
- [symbolize.py](../../../../apps/tools/symbolize.py)
- [tb_bridge.py](../../../../apps/tools/tb_bridge.py) / [tb_bridge_test.py](../../../../apps/tools/tb_bridge_test.py)
- [reload.lua](../../../../apps/tools/vlc/lua/extensions/reload.lua)
- [watch_log.ps1](../../../../apps/tools/watch_log.ps1)
- [README.md](../../../agents/README.md)
- [harness_map_architecture.html](../../../agents/harness_map_architecture.html)
- [harness_map_architecture.archify.json](../../../agents/harness_map_architecture.archify.json)
- [harness_map_workflow.html](../../../agents/harness_map_workflow.html)
- [harness_map_workflow.archify.json](../../../agents/harness_map_workflow.archify.json)
- [numbering.md](../../../process/numbering.md)
- [protocol.md](../../../process/protocol.md)
- [registry.md](../../../process/registry.md)
- [newid.js](../../../process/scripts/newid.js)
- [README.md](../../../process/summary-page/README.md)
- [exp.md](../../../process/summary-page/exp.md)
- [general.md](../../../process/summary-page/general.md)
- [grill.md](../../../process/summary-page/grill.md)
- [template.html](../../../process/summary-page/template.html)
- [impl.md](../../../quality/impl.md)
- [refactor.md](../../../quality/refactor.md)
- [rfd.md](../../../quality/rfd.md)
- [categories.json](../../../../reports/tools/categories.json)
- [chat_utterances.py](../../../../reports/tools/chat_utterances.py)
- [housekeeping_candidates.py](../../../../reports/tools/housekeeping_candidates.py) / [housekeeping_candidates_test.py](../../../../reports/tools/housekeeping_candidates_test.py)
- [requirements.txt](../../../../reports/tools/requirements.txt)
- [stage_issue_memos.py](../../../../reports/tools/stage_issue_memos.py) / [stage_issue_memos_test.py](../../../../reports/tools/stage_issue_memos_test.py)
- [stats.py](../../../../reports/tools/stats.py)
- [wiki_support.py](../../../../reports/tools/wiki_support.py)

## RFD の一覧

点検が作り直す。手で直さない。

- [RFD0046](../../../memo/done/0046_workspace_10rfd.md) — Workspace 機構(Run 分類の物理フォルダ化と Runner/Viewer/optuna 統合)
- [RFD0053](../../../memo/done/0053_interval_gate_perf_ema_10rfd.md) — PRD 053: interval 発火の bucket-crossing 化 と perf メトリクスの時間重み EMA 化
- [RFD0054](../../../memo/done/0054_inspect_run_10rfd.md) — PRD 054: AI向けRun解析CLI `inspect_run.py`
- [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md) — PRD 061: Actor 設定カタログと eval スロットごとの方策 / network 指定
- [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md) — メトリクス trace チャネル: 統計（scalar）とは別に「1 件 = 1 レコード」を識別子付きで出す
- [RFD0076](../../../memo/done/0076_eval_session_drain_on_exit_10rfd.md) — PRD 076: 終了時の評価セッション排水
- [RFD0078](../../../memo/done/0078_replay_frame_history_integrity_10rfd.md) — ReplayBuffer の観測履歴・bootstrap stack 整合性修復 PRD
- [RFD0080](../../../memo/done/0080_harness_map_10rfd.md) — PRD 080: AI ハーネス動線マップ(harness_map)— 入口・条件読み・動線の可視化
- [RFD0084](../../../memo/done/0084_noisynet_10rfd.md) — NoisyNet (Noisy Networks for Exploration) PRD
- [RFD0087](../../../memo/done/0087_review_agent_quality_viewpoints_10rfd.md) — PRD 087: レビューエージェントとレビュー観点の導入（プロセス契約の共有コア）
- [RFD0093](../../../memo/done/0093_attention_entropy_diagnostics_10rfd.md) — TransformerEncoder の attention エントロピー診断 PRD
- [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md) — Evaluation Trace — EvalPanel の遷移を step trace として表で見て、その時点を再生する PRD
- [RFD0095](../../../memo/done/0095_llm_wiki_10rfd.md) — LLM-Wiki 型のまとめの層（PRD の上流で、知見を題材と機構ごとに、実装の地図をアプリケーションと機能カテゴリごとにまとめる）PRD
- [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md) — 遷移の結果を Step の結果で運ぶ — 通知の中で読む遷移の結果を、終端の lane でもリセット前の値にする PRD
- [RFD0098](../../../memo/0098_temporl_skip_policy_10rfd.md) — TempoRL 対応（スキップ: 選んだ行動を続ける長さの学習）RFD
- [RFD0103](../../../memo/done/0103_temporl_reference_alignment_10rfd.md) — TempoRL 第二弾（著者の実装との差の洗い出しと是正）PRD
- [RFD0114](../../../memo/0114_findings_intake_and_fix_rfd_10rfd.md) — 課題の記録を issue（1 課題 1 ファイル）に替え、仕事は issue・指示は RFD で持つ（台帳の退役、課題の仕組み、RFD の採番とフォルダの改め）RFD
- [RFD0116](../../../memo/0116_rnd_lifelong_novelty_10rfd.md) — RND による一生の新しさだけの腕（内的報酬の第一の腕）暫定 RFD
- [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md) — RFD0117: WARN の意味の線引きと、読まれない設定の検出 RFD
- [RFD0120](../../../memo/0120_issue_work_type_and_rfd_link_10rfd.md) — RFD0120: 課題の種類を仕事の種類にし、RFD との結び付けを課題の rfd 欄（Obsidian のリンク）に替える
- [RFD0131](../../../memo/0131_rfd_9xx_renumber_by_creation_date_10rfd.md) — RFD0131: 9xx の番号の RFD 57 本を、起票の日の順に 900 未満の連番へ振り直す RFD
- [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md) — 直近の系列の置き場の統一と、直前の行動を Perception に足す部品
- [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md) — 観測パイプライン（観測加工の定義と spec の一元化）と強制行動の `MakeAction` 入力化 暫定 RFD
- [RFD0170](../../../memo/0170_nn_trace_capture_unification_10rfd.md) — RFD0170: forward の名前付き出力を capture に一本化し、nn_trace を要求した step だけ作る RFD
- [RFD0182](../../../memo/0182_source_layout_10rfd.md) — ソース配置の見直し（置き場の規則、Agent の系統ごとのライブラリ、DQN のファイル分割、テストの参照範囲）RFD
- [RFD0189](../../../memo/0189_grill_premise_understanding_10rfd.md) — RFD0189: グリルの前に、判断に要る前提を開発者と共有して理解を確かめる（共通の前提・前提の表・欠けた前提）RFD
- [RFD0190](../../../memo/0190_dqn_design_doc_alignment_10rfd.md) — 設計文書200（DQN系Agent）の記述をコード・設定・用語集・ADRへそろえる RFD
- [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md) — RFD0191: RND の設定を段階ごとに組み替え、誤差で割らない内的報酬の式と、ためてからエポックで学ぶ predictor の補助学習を足す（Burda らの形へ寄せる） RFD
- [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md) — RFD0194: エラー・WARN・INFO が示す設定キーを完全キーにする（device の二重の fatal、指標名、用語の不整合 6 件を含む）
- [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md) — RFD0195: 文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にし、今使っている場所をすべて移す PRD
- [RFD0197](../../../memo/0197_conversation_options_summary_page_10rfd.md) — RFD0197: 会話のまとめページを作って随時更新し、間が空いてもスマホから見返せるようにする RFD
- [RFD0199](../../../memo/0199_agents_md_split_by_situation_10rfd.md) — RFD0199: AGENTS.md を状況別のファイルに分け、毎回読む量を減らす RFD
- [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md) — RFD0202: wiki に知見を積み上げ、引けるようにする（資料ごとのサマリ、問いで分けた概念のページ、横断的知見と見立て、会話からの書き込み）RFD
- [RFD0203](../../../memo/0203_wiki_page_yaml_header_10rfd.md) — RFD0203: wiki のページに YAML ヘッダを付け、Obsidian で一覧にする RFD
- [RFD0204](../../../memo/0204_branch_merge_conflict_assist_10rfd.md) — RFD0204: ブランチを main へ取り込むときの衝突を、両側の内容と文脈を読んで解く支援の RFD
- [RFD0208](../../../memo/0208_work_notes_harness_kind_summary_names_10rfd.md) — RFD0208: 作業の中で分かったことを残す（reports を作った流れで分けた置き場、wiki の種類「ハーネス」、サマリの名前）RFD
- [RFD0209](../../../memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md) — RFD0209: PPO 系（方策ベースの Agent の系統）と、方策ベースの学習に要る core の共通部品
- [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md) — RFD0210: Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件（設定の記録のファイル名、RunManager と EvalRunner の分割、episode group の対応、メトリクスの宣言の語と定義、Evaluation Trace の列、probe、観測のキー、テストの文字列）
- [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md) — RFD0211: NN と設定の部品・Env 個別の、挙動を変えない整理と、道具のテストの追加（Network の走査、SN の式、重みの写し、ProfiledValue の有無、報酬の変換と clip、DropMerge の Step と統計、BTR 変換・Optuna・Viewer のテスト）
- [RFD0212](../../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) — RFD0212: DQN の Actor・Learner・Replay・RND の、挙動を変えない整理（UQE の問い合わせと探索、行動側の診断の読み出し、Actor の設定の分け方、RND の方式の分岐、合わせた Q、分解の目標値、窓の規則と PER の鍵）
- [RFD0214](../../../memo/0214_core_tools_viewer_audit_fixes_10rfd.md) — RFD0214: 監査で見つかった基盤・道具・Metrics Viewer の不具合と小さな整理 10 件（空白の判定、JSON の空のオブジェクト、転送先のログのパス、補助ファイルの書き込みの失敗、NN の同名の入力と branch、Optuna の試行の終端とメトリクスの開き方、Viewer の統計と同値の極値、設計 200 の構築の手順）
- [RFD0219](../../../memo/0219_wiki_summary_list_page_10rfd.md) — RFD0219: wiki のサマリの一覧のページを道具が作り、点検のときに作り直す RFD
- [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md) — Atari のメトリクスに、最後の報酬からの長さと、RAM の滞在・条件・今の値・初めての時点の畳み方を足す RFD
- [RFD0221](../../../memo/0221_atari_life_loss_penalty_10rfd.md) — Env の出来事ごとの報酬の設定を `reward` にそろえ、Atari で Life を失った step に報酬を足す RFD
- [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md) — RFD0231: housekeeping に、使う側のリポジトリが自分の候補の行を足せる口を作る
- [RFD0232](../../../memo/0232_per_is_weight_normalization_10rfd.md) — RFD0232　PER の重要度重みの正規化を選び、Q ネットの更新幅を測る
- [RFD0236](../../../memo/0236_dqn_learner_realtime_10rfd.md) — RFD0236　DQN の観測転送・行対応表と Learner ごとの経験作成

## 課題

issueの道具（`wiki_support.py maps`）が作り直す。手で直さない。

<!-- issues:begin -->
| ID | 状態 | WSJF | 待ち | 対象 | 工程 | 領域 | 分類 | 種類 | RFD | AIの判定 | 課題 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [issue-20261111-3986b7](../../../management/issues/issue-20261111-3986b7.md) | 対応中 | 3.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | テストを回す範囲・回数と、テストの控え・ログの置き場の決まりが無く、実装の時間と .scratch が膨らむ |
| [issue-20261218-454e5e](../../../management/issues/issue-20261218-454e5e.md) | 対応中 | 2.6 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0231](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md) | 残件有り | anet-lab の housekeeping に、anet-lab を使う側のリポジトリが、anet-lab を書き換えずに自分の候補の行を足せる口が無い |
| [issue-20261125-a19ab8](../../../management/issues/issue-20261125-a19ab8.md) | 対応中 | 2.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | AI の応答が今の決まりと成果物に沿う案に寄り、根本策や既存から外れる別案を、本筋と分けて示す場所が無い |
| [issue-20261119-25e4d0](../../../management/issues/issue-20261119-25e4d0.md) | 調査中 | 2.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0198](../../../memo/0198_reread_after_compaction_10rfd.md) | 残件有り | 会話が要約されたあと、続ける工程の手順を読み直さずに進めてしまう（読み直しを促す仕掛けが無い） |
| [issue-20261125-822a3e](../../../management/issues/issue-20261125-822a3e.md) | 対応中 | 1.6（引継ぎ） | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0202](../../../memo/0202_wiki_accumulate_and_lookup_10rfd.md) | 残件有り | wiki に知見が積み上がりにくく、引きにくい（質疑の答えを残す経路、題材をまたぐ知見、サーベイと公開実装の事例、「今の結論」と目録の長さ） |
| [issue-20261123-2cda10](../../../management/issues/issue-20261123-2cda10.md) | 調査中 | 1.5 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能追加 | — | 判定不能 | レビューの出し方（2 モデルのクロスレビューを使うか、Claude 側を API とサブスクのどちらで動かすか、どのモデルを使うか）を切り替える設定が無く、そのたびに個人の CLAUDE.md・AGENTS.md・スキル・スクリプトの文面を書き換えている |
| [issue-20261104-52ffba](../../../management/issues/issue-20261104-52ffba.md) | 対応中 | 1.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 課題の仕組みに残る改善点をまとめて管理する（段階に分けた RFD の「実装済み」の時機ほか） |
| [issue-20261126-56483f](../../../management/issues/issue-20261126-56483f.md) | 対応中 | 1.3 | — | ハーネス | その他 | 311_dev_tools | 開発 | 機能追加 | [RFD0204](../../../memo/0204_branch_merge_conflict_assist_10rfd.md) | 判定不能 | ブランチをまたぐマージの衝突（番号の重なり・wiki の追記・生成物）を、両側の内容と文脈を読んで解く AI の支援が無い |
| [issue-20261103-955e50](../../../management/issues/issue-20261103-955e50.md) | 調査中 | 1.2 | — | コード | RFD | 318_rl_core, 317_metrics, 110_runner_app, 311_dev_tools, 120_metrics_viewer | UI | 機能追加 | [RFD0081](../../../memo/0081_evalpanel_episode_trace_10rfd.md) | 残件有り | EvalPanel のゲームを trace へ出す — dormant タグの trace を鏡写しインスタンスへ結び付け、trace 行の時刻で振り返る |
| [issue-20261103-23d185](../../../management/issues/issue-20261103-23d185.md) | 対応中 | 0.9 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0187](../../../memo/0187_issue_list_views_10rfd.md) | 残件有り | issue の一覧の見せ方（依存のツリー、スプレッドシート、見やすい表） |
| [issue-20261205-6727bc](../../../management/issues/issue-20261205-6727bc.md) | 対応中 | 0.8 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能追加 | [RFD0219](../../../memo/0219_wiki_summary_list_page_10rfd.md) | 残件有り | wiki のサマリを一覧するページが無く、Obsidian を使わない読み手がサマリを題名で探せない |
| [issue-20261227-5dca5f](../../../management/issues/issue-20261227-5dca5f.md) | 未着手 | 9.0 | — | 文書 | 監査 | 120_metrics_viewer, 312_util, 311_dev_tools | UI | 不整合 | — | 残件有り | 用語集が Metrics Viewer の起動時にもワークスペースのパスをそのまま指定できると読める |
| [issue-20261227-dd6657](../../../management/issues/issue-20261227-dd6657.md) | 未着手 | 9.0 | — | 文書 | 監査 | 311_dev_tools | 開発 | 不整合 | — | 残件有り | 設計 160 の Optuna の図で、集計ファイルを保存する順番と試行を完了にする順番が逆になっている |
| [issue-20261227-be7b5c](../../../management/issues/issue-20261227-be7b5c.md) | 未着手 | 8.0 | — | 文書 | 監査 | 317_metrics, 318_rl_core, 311_dev_tools | 学習基盤 | 不整合 | — | 残件有り | 用語集の metrics 定義レコードで trace の項目と設定から定義を復元する条件が分からない |
| [issue-20261225-020d4e](../../../management/issues/issue-20261225-020d4e.md) | 未着手 | 6.5 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | Optuna の DropMerge 探索が書く NN の設定を Agent が読まず、どの試行も同じ網で動く |
| [issue-20261213-ab6180](../../../management/issues/issue-20261213-ab6180.md) | 未着手 | 6.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 課題メモの部分ステージで桁の足りない ID が複数の課題に一致する |
| [issue-20261230-3225f7](../../../management/issues/issue-20261230-3225f7.md) | 未着手 | 5.5 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | YAML ヘッダの「道具が管理するキー」が、書く側のキーとは別の手書きの集合で決まる |
| [issue-20261227-f6c003](../../../management/issues/issue-20261227-f6c003.md) | 未着手 | 4.5 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | inspect_run の trace-csv が読み取りに失敗しても途中までの CSV で既存ファイルを置き換え、成功を返す |
| [issue-20261202-580f5d](../../../management/issues/issue-20261202-580f5d.md) | 未着手 | 4.3 | — | コード | 実装 | 311_dev_tools, 316_config | 開発 | 不具合 | — | 残件有り | 既定キー監査が Metrics Viewer の Python 代入 4 行を設定として誤検出する |
| [issue-20261225-c76634](../../../management/issues/issue-20261225-c76634.md) | 未着手 | 4.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | Optuna の道具の採点・seed の集約・重複の扱い・格子探索の再開を確かめるテストが無い |
| [issue-20261123-6b991d](../../../management/issues/issue-20261123-6b991d.md) | 未着手 | 4.0 | — | 文書 | 監査 | 311_dev_tools, 321_agent_core | 開発 | 調査 | — | 残件有り | 状態が中身と合わない課題が 3 件ある（対応中なのに実装計画も最近の作業も無い 23d185・52ffba、RFD が着手しないと書くのに未着手の 6f6c73） |
| [issue-20261213-3a3761](../../../management/issues/issue-20261213-3a3761.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 課題の area を検証するたびに分類ファイルを読み直して全パターンを組み立てる |
| [issue-20261213-ae1793](../../../management/issues/issue-20261213-ae1793.md) | 未着手 | 4.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 課題メモの部分ステージで準備中に別途ステージされた本文が消える場合がある |
| [issue-20261225-1f5c99](../../../management/issues/issue-20261225-1f5c99.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | Run の形で書き出す Python の道具が 2 つとも書き手を自前で持ち、評価の名前の改名が片方にしか入っていない |
| [issue-20261225-66f329](../../../management/issues/issue-20261225-66f329.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 定点統計の churn が改名をたどらず、移したファイルの変更回数を少なく数える |
| [issue-20261213-5a25bc](../../../management/issues/issue-20261213-5a25bc.md) | 未着手 | 3.5 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 部分ステージ後に同じ行を直すと統計の変更行数が二重に積み上がる |
| [issue-20261227-306e50](../../../management/issues/issue-20261227-306e50.md) | 未着手 | 3.5 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | MLflow bridge が gzip の取り込み途中に末尾までの遅延をゼロと表示する |
| [issue-20261230-13d0da](../../../management/issues/issue-20261230-13d0da.md) | 未着手 | 3.5 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | メトリクスの定義に項目を 1 つ足すと、inspect_run の中だけで 5〜6 か所を直すことになる |
| [issue-20261230-930d2d](../../../management/issues/issue-20261230-930d2d.md) | 未着手 | 3.5 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | Optuna の後半の窓と要約の目的は domain の側で変えられるように見えるが、共通の側が名前と値を固定で持つ |
| [issue-20261123-c455b5](../../../management/issues/issue-20261123-c455b5.md) | 未着手 | 3.3 | — | コード | 実装 | 311_dev_tools, 110_runner_app | 開発 | 不具合 | — | 残件有り | 既定のスイートの batchrun_fatal_error_handling_test が、前の Run の重みを読む段を持つキューを既定にした bat で、重みが無い段を失敗に数えて落ちる |
| [issue-20261225-467068](../../../management/issues/issue-20261225-467068.md) | 未着手 | 3.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | MLflow bridge が、設定の控えの無い Run が 1 つあると、ほかの Run も取り込まずに止まる |
| [issue-20261227-892818](../../../management/issues/issue-20261227-892818.md) | 未着手 | 3.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | Optuna の格子探索で Ctrl+C を押しても待機中の試行が続けて起動する |
| [issue-20261227-f6b391](../../../management/issues/issue-20261227-f6b391.md) | 未着手 | 3.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | inspect_run の metrics で完全一致と glob を併用すると、原本にしかない tag が結果から抜ける |
| [issue-20261230-8d787e](../../../management/issues/issue-20261230-8d787e.md) | 未着手 | 3.0 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | 統計の設定キーの数え方が「現在」と「4 週前」で別々に書かれている |
| [issue-20261226-cfa28e](../../../management/issues/issue-20261226-cfa28e.md) | 未着手 | 2.7 | — | コード | RFD | 311_dev_tools, 316_config | 開発 | 不整合 | — | 残件有り | 設定のエラー文を検査する道具（RFD0194）の期待の一覧が、今のコードと 66 組ずれていて、完全キーの抜けを見分けられない |
| [issue-20261227-7018a0](../../../management/issues/issue-20261227-7018a0.md) | 未着手 | 2.7 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | inspect_run の各コマンドがキャッシュと原本の選択、読み取る範囲を個別に決めている |
| [issue-20261230-18bef4](../../../management/issues/issue-20261230-18bef4.md) | 未着手 | 2.7 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | 課題の状態の意味（本版か・着手中か・並びの区分）が、2 つの道具に文字列の並びで散っている |
| [issue-20261230-e80790](../../../management/issues/issue-20261230-e80790.md) | 未着手 | 2.7 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | Optuna の run-study に引数を 1 つ足すと、手書きの列挙を 4 か所そろえる必要があり、すでに食い違っている |
| [issue-20261201-bdf47c](../../../management/issues/issue-20261201-bdf47c.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | 調査 | — | 残件有り | ブランチのマージで移動前の wiki へのリンクを探す範囲を絞れるか調べる |
| [issue-20261202-44ff00](../../../management/issues/issue-20261202-44ff00.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools, 324_dqn | 開発 | 不具合 | — | 残件無し | Replay の先読み中に、記憶の行の優先度更新を調べる DQN テストがまれに失敗する |
| [issue-20261202-881930](../../../management/issues/issue-20261202-881930.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 先行する非同期ログが core のログ件数テストに混ざる |
| [issue-20261212-371793](../../../management/issues/issue-20261212-371793.md) | 未着手 | 2.3 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | — | 残件有り | クラス構成の指針（9 行と、口の切れ目を確かめる 5 つの問い）が RFD0142 の材料の節にしか無く、実装のレビュー観点と RFD のグリルの決まりに置かれていない |
| [issue-20261213-9798ca](../../../management/issues/issue-20261213-9798ca.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools, 324_dqn | 開発 | 調査 | — | 残件有り | DQN の actor_beta テストで外的報酬だけの行動と内的報酬を含む行動が全 64 行で一致し、検査が失敗することがある |
| [issue-20261213-e51fdd](../../../management/issues/issue-20261213-e51fdd.md) | 未着手 | 2.3 | — | ハーネス | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 定点統計で課題数と RFD の状態を別々に単票から読み直している |
| [issue-20261225-c81372](../../../management/issues/issue-20261225-c81372.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | Optuna の共通 runtime に、転送するだけのクラス、届かない代わりの処理、4 回書いた結果の保存が残る |
| [issue-20261227-36da73](../../../management/issues/issue-20261227-36da73.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | Optuna の並列探索で同じ設定を同時に提案すると両方が重複扱いになる |
| [issue-20261227-64f554](../../../management/issues/issue-20261227-64f554.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | Optuna の格子探索を強制終了した後、heartbeat が有効でも試行が RUNNING のまま残る |
| [issue-20261227-c6d941](../../../management/issues/issue-20261227-c6d941.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | Optuna の格子探索を別の seed で再開すると、前回の実行待ちの試行が今回の件数を消費する |
| [issue-20261230-394a49](../../../management/issues/issue-20261230-394a49.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | LibTorch と wxWidgets の準備手順が 2 つの workflow に写してあり、同じキャッシュのキーを共有する |
| [issue-20261230-9e9ee6](../../../management/issues/issue-20261230-9e9ee6.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | MLflow と TensorBoard の bridge が、メトリクスの原本を途中から読み継ぐ処理を別々に持つ |
| [issue-20261103-5addea](../../../management/issues/issue-20261103-5addea.md) | 未着手 | 2.2 | — | コード | RFD | 311_dev_tools, 318_rl_core, 315_nn, 312_util, 317_metrics, 321_agent_core, 319_gui, 316_config, 322_env_individual, 324_dqn, 110_runner_app, 325_muzero, 313_profiling | 開発 | リファクタリング | [RFD0079](../../../memo/0079_cpp_internal_linkage_convention_10rfd.md) | 残件有り | RFD0079: .cpp の内部リンケージと namespace インデント規約 |
| [issue-20261127-692b3e](../../../management/issues/issue-20261127-692b3e.md) | 未着手 | 2.0 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | RFD・ADR の採番が、ほかのワークツリーと main に無いブランチの番号を見ないので、並行の作業で同じ番号が重なる |
| [issue-20261225-64ab5f](../../../management/issues/issue-20261225-64ab5f.md) | 未着手 | 2.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 定常整備の監査が起票する課題が解決する課題より多く、解決でない課題が 4 週で 196 件から 301 件へ増えた |
| [issue-20261103-58696c](../../../management/issues/issue-20261103-58696c.md) | 未着手 | 1.9 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0112](../../../memo/0112_claude_memory_tidy_10rfd.md) | 残件有り | Claude Code の memory の定期整備（`anet-tidy-memory` と housekeeping の候補 `memory-tidy`） |
| [issue-20261216-3e29b1](../../../management/issues/issue-20261216-3e29b1.md) | 未着手 | 1.9 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 会話だけでも wiki が書き換わるのに、wiki のコミットがセッションごとの手作業のままで、コミット漏れと、どのセッションの変更か分からない差分が起きやすい |
| [issue-20261123-98baff](../../../management/issues/issue-20261123-98baff.md) | 未着手 | 1.8 | — | 文書 | 実装 | 311_dev_tools | 開発 | 不整合 | — | 残件有り | docs のリンク切れが実装の前から 258 件あり、memo README のリンク切れ検査が空にならないので、新しく切れたリンクを見分けられない |
| [issue-20261119-9afcf4](../../../management/issues/issue-20261119-9afcf4.md) | 未着手 | 1.7 | — | コード | RFD | 311_dev_tools, 321_agent_core | 開発 | リファクタリング | — | 残件有り | テストごとに書かれている代役の Agent 8 個を、基盤のテスト用の口の代役へ寄せる |
| [issue-20261103-0ef7b8](../../../management/issues/issue-20261103-0ef7b8.md) | 未着手 | 1.6 | — | コード | RFD | 317_metrics, 311_dev_tools, 316_config, 318_rl_core, 321_agent_core, 120_metrics_viewer, 110_runner_app | UI | 機能改善 | [RFD0108](../../../memo/0108_metrics_tag_numbering_10rfd.md) | 残件有り | メトリクスの tag の番号を全体で振り直す（群の番号と群の中の番号） |
| [issue-20261103-61d771](../../../management/issues/issue-20261103-61d771.md) | 未着手 | 1.6 | — | コード | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0156](../../../memo/0156_cicd_improvement_10rfd.md) | 残件有り | CI/CD 改善（ビルド・テスト自動化、定点ジョブ、LLM 補助） |
| [issue-20261115-3e5b77](../../../management/issues/issue-20261115-3e5b77.md) | 未着手 | 1.6 | — | 文書 | その他 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 設計160（アプリケーションとツール）に開発環境の道具の記述が混ざっているので、開発環境の文書へ分けて整える |
| [issue-20261211-d528a3](../../../management/issues/issue-20261211-d528a3.md) | 未着手 | 1.6 | — | コード | その他 | 311_dev_tools, 316_config | 開発 | リファクタリング | — | 残件有り | 設定を変えたときの確かめの段取りと検査の道具が RFD0072 の検証資材の中にある |
| [issue-20261212-9fa9f8](../../../management/issues/issue-20261212-9fa9f8.md) | 未着手 | 1.5 | — | コード | その他 | 110_runner_app, 320_env_core, 321_agent_core, 319_gui, 311_dev_tools | 基盤 | 機能追加 | — | 残件有り | Runner が Env・Agent を共有ライブラリ（DLL）から実行時に読み込めず、足すには anet-lab のビルドと Runner の初期化の一覧を書き換える必要がある |
| [issue-20261103-52bda0](../../../management/issues/issue-20261103-52bda0.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 321_agent_core, 120_metrics_viewer, 311_dev_tools | UI | 機能改善 | [RFD0096](../../../memo/0096_metrics_step_axis_interval_10rfd.md) | 残件有り | メトリクスの横軸と間隔を数える単位を分ける |
| [issue-20261110-9d4e5a](../../../management/issues/issue-20261110-9d4e5a.md) | 未着手 | 1.4 | — | コード | その他 | 311_dev_tools | 開発 | 機能追加 | — | 残件有り | C++ の単純な書き方の問題を機械で検出する仕組み（lint・静的解析）が無い |
| [issue-20261124-707776](../../../management/issues/issue-20261124-707776.md) | 未着手 | 1.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | リファクタリング | [RFD0199](../../../memo/0199_agents_md_split_by_situation_10rfd.md) | 残件有り | AGENTS.md の全文を毎回読み、ビルド・Run・コミットメッセージなど状況ごとの決まりまで読み込む |
| [issue-20261227-3e65c0](../../../management/issues/issue-20261227-3e65c0.md) | 未着手 | 1.4 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | workspace を移動して MLflow bridge を再起動すると、同じ Run を新規に登録し直す |
| [issue-20261103-71bb9a](../../../management/issues/issue-20261103-71bb9a.md) | 未着手 | 1.2 | — | コード | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0157](../../../memo/0157_test_line_coverage_10rfd.md) | 残件有り | 行カバレッジ計測（OpenCppCoverage） |
| [issue-20261103-7227bf](../../../management/issues/issue-20261103-7227bf.md) | 未着手 | 1.2 | — | コード | RFD | 311_dev_tools, 317_metrics | 開発 | 機能追加 | [RFD0153](../../../memo/0153_q_statistics_config_screening_10rfd.md) | 残件有り | Q 値統計による多環境ハイパラ健全性スクリーニング |
| [issue-20261103-dbe666](../../../management/issues/issue-20261103-dbe666.md) | 未着手 | 1.2 | — | コード | RFD | 322_env_individual, 318_rl_core, 311_dev_tools | Env | 調査 | [RFD0163](../../../memo/0163_dropmerge_neet_diagnostics_10rfd.md) | 残件有り | DropMerge の NEET 診断（trace で足りるか確かめてから指標化） |
| [issue-20261115-657248](../../../management/issues/issue-20261115-657248.md) | 未着手 | 1.2 | — | コード | ハーネス保守 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 既存のソースと設定を、最新の規約（include の順・クラス宣言の区切り・関数名の形など）に合わせてまとめて点検し直す |
| [issue-20270101-14df65](../../../management/issues/issue-20270101-14df65.md) | 未着手 | 1.1 | — | コード | その他 | 311_dev_tools | 開発 | 機能追加 | — | 未確認 | Run の分析・起動と管理・統計の取得を AI から呼べる MCP サーバーが無い |
| [issue-20261103-c16aab](../../../management/issues/issue-20261103-c16aab.md) | 未着手 | 1.0 | — | コード | RFD | 320_env_core, 322_env_individual, 312_util, 120_metrics_viewer, 311_dev_tools | UI | 機能追加 | [RFD0154](../../../memo/0154_scalar_threshold_rate_10rfd.md) | 残件有り | スカラー閾値越え率の汎用化（Observation 層 / Viewer 層） |
| [issue-20261105-f4b870](../../../management/issues/issue-20261105-f4b870.md) | 未着手 | 1.0 | — | コード | その他 | 311_dev_tools, 315_nn | アルゴリズム | 調査 | — | 判定不能 | LLM が NN の重みを直接読み書きする試み（Weight-Space Programming）を anet で試す |
| [issue-20261218-54080d](../../../management/issues/issue-20261218-54080d.md) | 未着手 | 1.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0229](../../../memo/0229_rfd_yaml_header_with_issues_10rfd.md) | 残件有り | RFD に YAML ヘッダが無く、RFD を読んでいるときに、その RFD を指す課題（元になった課題）を RFD の側から引けない |
| [issue-20261103-b13ed2](../../../management/issues/issue-20261103-b13ed2.md) | 未着手 | 0.8 | — | コード | RFD | 311_dev_tools | 開発 | 機能改善 | [RFD0185](../../../memo/0185_release_packaging_cmake_10rfd.md) | 残件有り | リリース物の組み立てを CMake（install・CPack・ワークフロー preset）へ移し、手元でも同じコマンドで作れるようにする |
| [issue-20261126-4c7b4e](../../../management/issues/issue-20261126-4c7b4e.md) | 対応中 | 1.6 | [issue-20261125-822a3e](../../../management/issues/issue-20261125-822a3e.md) | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0203](../../../memo/0203_wiki_page_yaml_header_10rfd.md) | 残件有り | サマリのページに YAML ヘッダが無く、Obsidian で題名や材料の日付を列にした一覧を作れない |

着手できる 75 / 待ち 1 / 保留 0 / 次版 0 / 解決 0
<!-- issues:end -->
