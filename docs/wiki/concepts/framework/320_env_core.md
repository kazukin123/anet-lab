---
title: 320 Env 共通基盤
page_kind: フレームワーク
aliases:
  - 320_env_core
description: SingleDiscreteEnvとBatchEnv、spec・state・Reset・Step、factoryとBuilderの共通契約を扱う。
updated: 2026-12-20
---
# 320 Env 共通基盤

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [フレームワーク](../../index.md#フレームワーク)

## 概要・責務

- SingleDiscreteEnvとBatchEnv、spec・state・Reset・Step、factoryとBuilderの共通契約を扱う。（出典: [環境](../../../design/120_environments.jp.md)、§1.1・§2・§3）。
- Envは基盤の外で書ける拡張点で、`anet/env.hpp`の基底型でEnvとそのfactoryを実装し、`EnvRepository::Regist`で登録する（出典: [ANETフレームワーク全体概要](../../../design/010_framework_overview.jp.md)、§4.3）。
- `EnvRepository`はclass IDごとにsingleかbatchのfactoryの一方を保持し、同じclass IDの登録は例外にして、先に登録したfactoryを残す（出典: [環境](../../../design/120_environments.jp.md)、§3）。

## 成立の経緯

- 2026-07-18: ImageCls batch-native env の seam：EnvRepository を single/batch variant 化＋Factory/Builder 再レイヤ（出典: [ADR 0009](../../../adr/0009-imagecls-batch-env-seam.md)、本文）。
- 2026-07-20: ImageCls 専用 batch 入力コンポーネント / BatchEnv adapter（出典: [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md)、題・目的）。
- 2026-08-21: Envインスタンスname RFD（出典: [RFD0037](../../../memo/done/0037_env_instance_name_10rfd.md)、題・目的）。
- 2026-08-21: Envログ name prefix 自動付与 RFD（出典: [RFD0038](../../../memo/done/0038_env_log_auto_prefix_10rfd.md)、題・目的）。
- 2026-09-03: 評価セッションの N 本集約は BatchEnv デコレータと開始時動的グラントで行う（出典: [ADR 0034](../../../adr/0034-eval-session-aggregation-in-batchenv-decorator.md)、本文）。
- 2026-09-04: 評価セッション契約: eval_batch_size（lane 数）と eval_episodes（本数）で N 本平均を 1 点として記録する（出典: [RFD0060](../../../memo/done/0060_eval_batch_episodes_10rfd.md)、題・目的）。
- 2026-09-05: メトリクス trace チャネル: 統計（scalar）とは別に「1 件 = 1 レコード」を識別子付きで出す（出典: [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md)、題・目的）。
- 2026-09-13: エピソード長は SHARED でも Step() 回数とし、episode return の総和とは非対称にする（出典: [ADR 0043](../../../adr/0043-episode-steps-shared-scope-is-step-count.md)、本文）。
- 2026-09-17: RFD0075: エピソード長の汎用メトリクス化と評価セッションの実行ログ（出典: [RFD0075](../../../memo/done/0075_episode_steps_and_eval_session_log_10rfd.md)、題・目的）。
- 2026-09-19: RFD0061: Actor 設定カタログと eval スロットごとの方策 / network 指定（出典: [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md)、題・目的）。
- 2026-09-24: Envのdevice指定を文字列へ移し指定値と実効deviceを分けた（出典: [RFD0070](../../../memo/done/0070_device_spec_auto_10rfd.md)、確定したD1・D3・D9）。
- 2026-10-19: Evaluation Trace の列はメトリクスの定義と分けて番号付きで宣言し、遷移の時点に合う target だけを読む（出典: [ADR 0057](../../../adr/0057-eval-trace-columns-declared-apart-from-metrics-and-read-at-transition-time.md)、本文）。
- 2026-10-20: BatchEnv の Step は終端の lane をリセットせず、Runner が通知のあとに終わったエピソードをリセットする（後にADR0060で取消）（出典: [ADR 0059](../../../adr/0059-batchenv-step-does-not-reset-runner-resets-ended-episodes-after-notification.md)、本文）。
- 2026-10-20: 遷移の結果は Step の結果で運び、速報値か確定値かは読むイベントで分ける（出典: [ADR 0060](../../../adr/0060-transition-results-travel-in-step-result-and-event-decides-provisional-or-final.md)、本文）。
- 2026-10-20: 遷移の結果をStepの結果へ移しBatchEnvの自動リセットをStep内に戻した（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、§4.1 D1・D2）。
- 2026-10-21: Env遷移の値をstep traceへ渡す読み口を接続した（出典: [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md)、§4.2 D5・D9）。
- 2026-10-26: Envのframe_skipとは別の層として、Actorが行動を続けるスキップと判断の旗を共通の経験へ渡す境界を定めた（出典: [RFD0098](../../../memo/0098_temporl_skip_policy_10rfd.md)、§4 D15・§5.5）。
- 2026-11-12: Runで作らなかった登録済みのEnvのクラスの設定キーを、読まれない設定キーの一覧に出さない在庫として記録する口（`MarkUnusedConfigInventory`）を足し、選んだEnvのfactoryに構築時の設定の検証をさせるようにした（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§4 D4・D5）。
- 2026-11-19: Envの共通基盤のファイルを基盤のライブラリ（`src/core/base`、ターゲット`anet-core-base`）へ移した（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D3・D4）。
- 2026-11-21: `env.device`の文法の誤りと、知らないEnvのclass IDのエラーが、設定キーを完全キーで示すようにした（出典: [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md)、§5 D2・D8）。
- 2026-11-22: TensorSpecに値のスケールとstack軸の2つの属性を持たせ、キーを作る側（Envなど）が宣言する（出典: [ADR 0085](../../../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md)、本文）。
- 2026-11-23: 観測のspecの検査に、整数のdtypeか離散のキーが`Unscaled`（値のスケールが決まっていない）ならエラーにする検査を足した。Envは、観測のキーの性質としてスケールを宣言する（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.3 D17・D18・§7.3）。
- 2026-11-23: テストのタグで使う文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にそろえた（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D12・§9.6）
- 2026-12-01 Run の構築・評価・通知の処理を分け、episode group と lane の対応を BatchEnvSpec に集めた（出典: [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md)、§1.3・§4・§7）。
- 2026-12-05: Env の仕様に、補助データの鍵ごとの形と要素のラベルを宣言する `aux_spec` を足した（出典: [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md)、§7.3）。
- 2026-12-05: 補助データの要素のラベルは、Env の仕様で宣言する（出典: [ADR 0105](../../../adr/0105-aux-data-element-labels-are-declared-in-envspec.md)、本文）。
- 2026-12-17: 1 本の Env が返した観測のキー・形・型が、BatchEnv の宣言（lane 0 の Env の宣言）と違えば、最初の Reset か Step で止める仕様を決めた。観測と 3 つの印を BatchEnv の結果の 1 行へ書く処理は、関数 1 つにまとめる（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§4 D3・D14・§6.4）。
- 2026-12-19: Env テストで優先抽選を使うときの初期優先度の指定を Replay の新しい設定に移した（出典: [RFD0232](../../../memo/0232_per_is_weight_normalization_10rfd.md)、§7）。

## 選ばなかった形

- group と lane の集約で、範囲外の env_index の扱いや lane ごとの Reset と Step の仕様を変える案は別課題に残した（出典: [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md)、§1.3・§4・§7）。
- episode開始通知とViewの開始表示 — 範囲外: 今回のゴールに効かず手動操作の時点ずれと同じ関心。再開条件: 0176_qvaluepanel_manual_action_state_alignmentで手動の時点ずれを決めるとき（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、§5）。
- ResetEndedEpisodesの段・外から読む値の写し・予備ALE — 不採用: 段の案は非同期学習を5〜8%遅くし、写しは埋め合わせを残し、予備ALEはAtari固有になる（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、§5・§4.1 D1/D2）。
- 速報値と確定値を別の鍵名に分ける形 — 不採用: Step結果が2組の値を持つ作りになり、現用の設定キー名も移行する必要がある（出典: [ADR 0060](../../../adr/0060-transition-results-travel-in-step-result-and-event-decides-provisional-or-final.md)、Considered Options）。
- 評価の終わりを driver 側（Runner）で sample 数を数えて決める形 — 不採用: 端数の padding は物理的に Source 側で必須なので処理が二重になり、汎用の EvalRunner が valid 件数という dataset の語彙を持つことになる（出典: [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md)、12.8 D5解決）。
- dormant tag の非生成を native ImageCls だけに限る形 — 不採用: 限るには class_id の比較か batch-native かの Env 種別の分岐が要り、どちらもフレームワークへの染み出しになる（出典: [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md)、12.7 D4解決）。
- 終了が早かった順に先着 N エピソードを採用する — 不採用: 長いエピソードは採用される前に打ち切られ、短いエピソードに偏る（出典: [ADR 0034](../../../adr/0034-eval-session-aggregation-in-batchenv-decorator.md)、Considered Options）。
- SHARED の episode_steps を Step 回数と lane 数の積にする — 不採用: 長さが並列度に依存する遷移数となり、PER_LANE と同じ尺度で比較できない（出典: [ADR 0043](../../../adr/0043-episode-steps-shared-scope-is-step-count.md)、Considered Options）。
- テストのタグや検証資材だけ旧い呼び名を残す形 — 不採用: 現行のテストと参照手順に旧名が残り、同じ変更の参照が分かれる（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D9・D12）
- ラベルを、Step と Reset の結果に足す文字列の対応で毎 step 運ぶ — 先送り（見送り）: 今は使い手がいない。再開条件: 使い手になる RFD が出たとき（出典: [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md)、§5.2）。
- ラベルを `EnvSpec.info` に入れる — 不採用: この欄は仕組みがよりどころにしないと決めてある（出典: [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md)、§5.2）。
- 画面が設定からラベルを読む — 不採用: 画面が Env の設定キーの書式を知り、Env が読んだ結果と食い違いうる（出典: [ADR 0105](../../../adr/0105-aux-data-element-labels-are-declared-in-envspec.md)、Considered Options）。
- 補助データを、値の tensor と「出す」の印の tensor の 2 本に分ける — 不採用: 値を読む口は Step の結果の鍵にあり、補助データは表示のための出口である（出典: [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md)、§5.2）。
- Env の観測が BatchEnv の宣言と違っても黙って写す形、キーの過不足だけを止めて形と型は変換する形 — 不採用（退けた）: Step の結果は初期化せずに作るので、足りないキーの行に不定の値が残る。変換する形は、型の違いが黙って通る（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§2 の P17・§10 の 2）。
- 1 本の Env が、BatchEnv の結果のメモリへ直接観測を書く形 — 範囲外: Env の拡張点の契約を作り替えることになり、写す回数を減らす別の関心である（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§1.3 の NG4）。

## 変えるときの条件

- 評価経路ごとの seed、lane 数、通知の順序と、SHARED・PER_LANE の group 対応を保つ（出典: [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md)、§1.3・§4・§7）。
一般の条件は[リファクタリング観点](../../../quality/refactor.md)の「ガードレール」、テストの充足は[定点統計](../../../../reports/stats/trend.md)の「テスト充足」を見る。

- batch-native移行後も既存Runner・Observer・GUIの接続とEnv nameを維持する（出典: [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md)、1.3 維持する外部contract）。
- Actor設定の移行でRunMode enumとEnv側の用途を変えない（出典: [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md)、5.2 Agent インタフェース）。
- 読み口と配線の整理でmetrics出力・定義レコード・WARN・fail-fastの文言と時機を変えない。同seed・決定的モードの短Runでchecksum・defs・WARNを比較する（出典: [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md)、§4.1 D3・§8 1）。
- Agentとreplayへ入る値、loss・Q、episode return・長さを保持する。Atari2構成と他Env・逐次/非同期の7構成で全点を比較し、実時間は交互3組、ばらつきが大きければ5組で性能低下を確認する（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、ゴールG3・§7 1/4）。
- 評価セッションの採用規則と@session_endの集約の読み口を変えない（出典: [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md)、§4.2 4・§4.3.4）。
- スキップを加えてもRunnerのstepとEnvのframe skipを変えない。無効時の4環境のmetrics checksumを着手前の基準と一致させる（出典: [Agentと学習](../../../design/110_agents_and_learning.jp.md)、§6.1；[RFD0098](../../../memo/0098_temporl_skip_policy_10rfd.md)、§5.9・§7の段0）。
- ファイルの置き場やライブラリを移すときは、着手前に保存した実行体と、RFD0128 §6.4の前後比較の組（seed 1本、決定的なbackend）で、全scalarの点、設定の記録、ログのWARNとERRORの行の一致を確かめ、テストのケースの数を前後でそろえる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D24・§6 C3・S3-6）。
- Env の RunMode は構築時に確定する。既存 Env の評価固有の初期状態は、Reset/Step の実行時引数をなくした後も維持する（出典: [ADR 0009](../../../adr/0009-imagecls-batch-env-seam.md)、Follow-up: PRD 037先行によるEnv name伝播）。
- 同じ seed、固定方策、決定的 backend では、並列評価の完了順、採用権を渡す順、結果の順を再現できる（出典: [ADR 0034](../../../adr/0034-eval-session-aggregation-in-batchenv-decorator.md)、Consequences）。
- env.device を省略した既存 Run が CPU の Env を使うことと、その動作を維持する（出典: [RFD0070](../../../memo/done/0070_device_spec_auto_10rfd.md)、受入基準）。
- テストのタグを改名する場合は、タグを指定する手順も追随させ、既定のテストを途中の変更でも実行できることを確かめる（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D4・§9.6）
- `aux_spec` は仕様どうしの比較（観測と行動の一致の検査）に入れない（出典: [ADR 0105](../../../adr/0105-aux-data-element-labels-are-declared-in-envspec.md)、Consequences）。
- `ThreadPoolDiscreteEnv` の worker は、BatchEnv の結果のうち自分の lane の行だけに書く。BatchEnv の結果に、worker どうしで共有する状態を足さない（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§4 D9）。

## 外の事例

- IGE の公開 BabyAI-Text 実装は同じ seed で reset し、保存した行動を再実行してから新規探索のカウンタを 0 に戻す。復帰に使う env.step はこのカウンタに含まれない。2026-11-07 確認の固定コミット bcb4052 には Atari と BabyAI 画像版の入口が無い（出典: [探索を補助する LLM に何を渡すか](../../../../reports/survey/llm_rl_exploration_information_2026-11-07.md)、§5、公開実装のコードを調べた報告）。
- TorchRL の TransformedEnv は入力の逆変換、元の Env の step、出力の順変換を順に実行する。Compose は逆変換を逆順に適用し、入出力のキーを対応付ける（出典: [Survey: TorchRL の設計と現状 ― Transforms、実装の参考、実験結果の比較元](../../../../reports/survey/torchrl_survey_2026-11-20.md)、3. Transforms「3.2 spec の変換とメソッドの使い分け」）。

## 関係

- 設計: [環境](../../../design/120_environments.jp.md)、§1.1・§2・§3。観測のspecのスケールとstack軸は[Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§2。
- 拡張点: [ANETフレームワーク全体概要](../../../design/010_framework_overview.jp.md)、§4.3。
- 置き場とテストの参照範囲: [ソース配置とライブラリの境界](../../../design/011_source_layout.jp.md)、「ライブラリとアプリ」「テスト」。
- ユーザーガイド: [Run実行ガイド](../../../design/020_user_guide_run.jp.md)。
- 含まれるアプリケーション: なし。
- [状態復元と行動再生の比較](../methods/return_and_explore.md#横断的知見)。

## ファイル

点検が作り直す。手で直さない。

- [env.hpp](../../../../src/core/base/include/anet/env.hpp)
- [env.cpp](../../../../src/core/base/src/env.cpp) / [env_test.cpp](../../../../src/core/base/src/env_test.cpp)

## RFD の一覧

点検が作り直す。手で直さない。

- [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md) — ImageCls 専用 batch 入力コンポーネント / BatchEnv adapter
- [RFD0060](../../../memo/done/0060_eval_batch_episodes_10rfd.md) — 評価セッション契約: eval_batch_size（lane 数）と eval_episodes（本数）で N 本平均を 1 点として記録する
- [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md) — PRD 061: Actor 設定カタログと eval スロットごとの方策 / network 指定
- [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md) — メトリクス trace チャネル: 統計（scalar）とは別に「1 件 = 1 レコード」を識別子付きで出す
- [RFD0070](../../../memo/done/0070_device_spec_auto_10rfd.md) — PRD 070: device 指定の auto 対応とキー体系統一
- [RFD0075](../../../memo/done/0075_episode_steps_and_eval_session_log_10rfd.md) — PRD 075: エピソード長の汎用メトリクス化と評価セッションの実行ログ
- [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md) — Evaluation Trace — EvalPanel の遷移を step trace として表で見て、その時点を再生する PRD
- [RFD0097](../../../memo/done/0097_env_auto_reset_after_notification_10rfd.md) — 遷移の結果を Step の結果で運ぶ — 通知の中で読む遷移の結果を、終端の lane でもリセット前の値にする PRD
- [RFD0098](../../../memo/0098_temporl_skip_policy_10rfd.md) — TempoRL 対応（スキップ: 選んだ行動を続ける長さの学習）RFD
- [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md) — RFD0117: WARN の意味の線引きと、読まれない設定の検出 RFD
- [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md) — 観測パイプライン（観測加工の定義と spec の一元化）と強制行動の `MakeAction` 入力化 暫定 RFD
- [RFD0182](../../../memo/0182_source_layout_10rfd.md) — ソース配置の見直し（置き場の規則、Agent の系統ごとのライブラリ、DQN のファイル分割、テストの参照範囲）RFD
- [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md) — RFD0194: エラー・WARN・INFO が示す設定キーを完全キーにする（device の二重の fatal、指標名、用語の不整合 6 件を含む）
- [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md) — RFD0195: 文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にし、今使っている場所をすべて移す PRD
- [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md) — RFD0210: Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件（設定の記録のファイル名、RunManager と EvalRunner の分割、episode group の対応、メトリクスの宣言の語と定義、Evaluation Trace の列、probe、観測のキー、テストの文字列）
- [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md) — RFD0211: NN と設定の部品・Env 個別の、挙動を変えない整理と、道具のテストの追加（Network の走査、SN の式、重みの写し、ProfiledValue の有無、報酬の変換と clip、DropMerge の Step と統計、BTR 変換・Optuna・Viewer のテスト）
- [RFD0212](../../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) — RFD0212: DQN の Actor・Learner・Replay・RND の、挙動を変えない整理（UQE の問い合わせと探索、行動側の診断の読み出し、Actor の設定の分け方、RND の方式の分岐、合わせた Q、分解の目標値、窓の規則と PER の鍵）
- [RFD0220](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md) — Atari のメトリクスに、最後の報酬からの長さと、RAM の滞在・条件・今の値・初めての時点の畳み方を足す RFD
- [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md) — RFD0228: 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える
- [RFD0232](../../../memo/0232_per_is_weight_normalization_10rfd.md) — RFD0232　PER の重要度重みの正規化を選び、Q ネットの更新幅を測る

## 課題

issueの道具（`wiki_support.py maps`）が作り直す。手で直さない。

<!-- issues:begin -->
| ID | 状態 | WSJF | 待ち | 対象 | 工程 | 領域 | 分類 | 種類 | RFD | AIの判定 | 課題 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [issue-20261227-aa93de](../../../management/issues/issue-20261227-aa93de.md) | 未着手 | 7.0 | — | 文書 | 監査 | 320_env_core | Env | 不整合 | — | 未確認 | 設計 120 の性能の説明が、既定のワーカー数を lane 数によらず論理 CPU 数から 2 を引いた本数としている |
| [issue-20261225-ef164c](../../../management/issues/issue-20261225-ef164c.md) | 未着手 | 6.0 | — | 文書 | 監査 | 320_env_core | Env | 不整合 | — | 残件有り | 設計 120 の EnvSpec の説明と Env 追加の確認事項に、観測の値のスケールの宣言が無く、135 への案内も無い |
| [issue-20261227-0ebb6f](../../../management/issues/issue-20261227-0ebb6f.md) | 未着手 | 5.5 | — | コード | 監査 | 320_env_core | Env | 不具合 | — | 未確認 | 離散 BatchEnv の GetTensor と GetTensorVector で lane を省くと、既定値の −1 で配列の範囲外を読む |
| [issue-20261225-d37882](../../../management/issues/issue-20261225-d37882.md) | 未着手 | 4.0 | — | コード | 監査 | 320_env_core | Env | リファクタリング | — | 残件有り | 複数 lane の Run が使う BatchEnvBuilder のスレッドプールの経路（自動の worker 数と、worker の優先度を下げる処理）を確かめるテストが無い |
| [issue-20261227-d2a5a1](../../../management/issues/issue-20261227-d2a5a1.md) | 未着手 | 3.7 | — | コード | 監査 | 320_env_core, 312_util | Env | 不具合 | — | 未確認 | Windows で Env の優先度変更タスクを全件投入できないと、先行ワーカーが破棄後のエラー記録先に書き込みうる |
| [issue-20261201-a79486](../../../management/issues/issue-20261201-a79486.md) | 未着手 | 3.5 | — | コード | 監査 | 316_config, 320_env_core | 基盤 | 不具合 | — | 残件有り | Env 別の設定記録で浮動小数点数の有効桁が失われる |
| [issue-20261225-8d5d24](../../../management/issues/issue-20261225-8d5d24.md) | 未着手 | 3.5 | — | コード | 監査 | 320_env_core | Env | リファクタリング | — | 残件有り | Env の基底が値の問い合わせ 3 つ（GetScalar・GetTensor・GetTensorVector）に既定を持たず、Env を 1 つ足すたびに nullopt を返すだけの関数を書く（23 の型で 57 個） |
| [issue-20261227-7a6fc2](../../../management/issues/issue-20261227-7a6fc2.md) | 未着手 | 3.5 | — | 文書 | 監査 | 320_env_core | Env | 不整合 | — | 未確認 | 設計 120 が案内する ADR 0009 に、評価の設定キーと休止条件、lane 名の古い説明が現行の規約として残る |
| [issue-20261111-006d9a](../../../management/issues/issue-20261111-006d9a.md) | 未着手 | 3.0 | — | コード | 監査 | 320_env_core | 学習基盤 | リファクタリング | — | 残件有り | env.cpp で lane 1 本分の Reset・Step の結果を書き込む処理が 4 か所に写され、GetAuxDataList も 3 つあり、数え方と範囲の外の扱いが食い違っている |
| [issue-20261225-0f8054](../../../management/issues/issue-20261225-0f8054.md) | 未着手 | 3.0 | — | コード | 監査 | 320_env_core | Env | 不具合 | — | 残件有り | env.worker_type の未知の値がエラーにならずスレッドプールで動き、順次実行のときは env.worker_threads の範囲外の値も通る |
| [issue-20261103-785e68](../../../management/issues/issue-20261103-785e68.md) | 未着手 | 2.0 | — | コード | RFD | 315_nn, 318_rl_core, 321_agent_core, 324_dqn, 319_gui, 320_env_core, 314_tensor, 312_util, 110_runner_app, 322_env_individual, 325_muzero | 開発 | リファクタリング | [RFD0169](../../../memo/0169_outside_core_extension_layout_10rfd.md) | 残件有り | anet-core の外で実装する拡張点とコード配置の規約 |
| [issue-20261212-9fa9f8](../../../management/issues/issue-20261212-9fa9f8.md) | 未着手 | 1.5 | — | コード | その他 | 110_runner_app, 320_env_core, 321_agent_core, 319_gui, 311_dev_tools | 基盤 | 機能追加 | — | 残件有り | Runner が Env・Agent を共有ライブラリ（DLL）から実行時に読み込めず、足すには anet-lab のビルドと Runner の初期化の一覧を書き換える必要がある |
| [issue-20261103-e29c92](../../../management/issues/issue-20261103-e29c92.md) | 未着手 | 1.4 | — | コード | 監査 | 321_agent_core, 320_env_core, 319_gui, 315_nn | 基盤 | リファクタリング | — | 残件有り | 名前→factoryのRepositoryと自動登録マクロを4か所で別々に実装し、重複登録の扱いが食い違う |
| [issue-20261103-182ca1](../../../management/issues/issue-20261103-182ca1.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 324_dqn, 315_nn, 320_env_core | 学習基盤 | 性能改善 | [RFD0180](../../../memo/0180_core_perf_candidates_202607_10rfd.md) | 残件有り | 2026-07 のコアの詳細レビューで挙がった性能の改善候補 5 件 |
| [issue-20261103-50644a](../../../management/issues/issue-20261103-50644a.md) | 未着手 | 1.4 | — | コード | RFD | 317_metrics, 320_env_core, 321_agent_core, 318_rl_core, 110_runner_app | UI | 機能追加 | [RFD0184](../../../memo/0184_eval_session_step_trace_10rfd.md) | 残件有り | 評価 session の step trace を Run の記録に残す |
| [issue-20261103-aa8701](../../../management/issues/issue-20261103-aa8701.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 321_agent_core, 324_dqn, 320_env_core | 学習基盤 | 機能追加 | [RFD0143](../../../memo/0143_serialize_10rfd.md) | 残件有り | Run Serialization（Run 全体 Save / Load） |
| [issue-20261109-adc5c4](../../../management/issues/issue-20261109-adc5c4.md) | 未着手 | 1.4 | — | コード | 監査 | 321_agent_core, 320_env_core, 319_gui, 315_nn | 基盤 | リファクタリング | — | 残件有り | Agent・Env・View・NNモジュールの4つのRepositoryが同じ形を別々に実装し、登録と取り出しの関数名もそろっていない |
| [issue-20261103-c16aab](../../../management/issues/issue-20261103-c16aab.md) | 未着手 | 1.0 | — | コード | RFD | 320_env_core, 322_env_individual, 312_util, 120_metrics_viewer, 311_dev_tools | UI | 機能追加 | [RFD0154](../../../memo/0154_scalar_threshold_rate_10rfd.md) | 残件有り | スカラー閾値越え率の汎用化（Observation 層 / Viewer 層） |

着手できる 18 / 待ち 0 / 保留 0 / 次版 0 / 解決 0
<!-- issues:end -->
