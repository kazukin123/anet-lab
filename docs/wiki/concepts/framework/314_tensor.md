---
title: 314 テンソル処理
page_kind: フレームワーク
aliases:
  - 314_tensor
  - LaneTimeTensorStore
  - tensor_store
  - Forwarder
  - ForwarderBuilder
  - Perception
  - FrameStack
  - 観測の加工
description: device転送とframe stack、観測の加工（Forwarderの並び）を担い、sampleのTensorとCPUに残すmetadata、非同期転送の寿命を扱う。
updated: 2026-12-28
---
# 314 テンソル処理

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [フレームワーク](../../index.md#フレームワーク)

## 概要・責務

- device転送とframe stackを担い、sampleのTensorとCPUに残すmetadata、非同期転送の寿命を扱う。（出典: [ReplayBuffer](../../../design/150_replay_buffer.jp.md)、§2.2・§2.3）。
- `LaneTimeTensorStore`は、lane一式のtensorを`Append`で時間順に保持し、laneと時間を指定して読む。たまっている範囲の全体は`GetAll`で、キーごとに`[ためた時刻の数, lane数, …]`の形のまま、複製を作らずに器の記憶域を指して読め、空の器で呼ぶと止まる。RNDのrolloutの補助学習と、PPO系のrolloutに使う。ためた経験を1回の更新で使い切る学習は、器が埋まったら`GetAll`で全体を読み、更新のあとに`Clear`で空にする（出典: [ReplayBuffer](../../../design/150_replay_buffer.jp.md)、§3；[RND による新しさの評価と内的報酬](../../../design/212_rnd_lifelong_novelty.jp.md)、§5；[方策ベースの学習の共通部品](../../../design/115_on_policy_learning.jp.md)、§5）。
- `Forwarder` は TensorDict を受け渡す共通の口で、Network も実装する。`ForwarderBuilder` は依頼と入力 spec を受けて、入出力 spec を持つ `SpecForwarder` を作る。部品の種類は公開の登録口で追加できる（出典: [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§1・§5）。
- Forwarder の部品は基盤の外で書ける拡張点で、`anet/forwarder.hpp` の `ForwarderModule`・`ForwarderModuleFactory` を実装し、`RegisterForwarderModuleFactory` で登録する。変更の要らない依頼の部品は `MakePassThroughForwarder` を使える（出典: [ANETフレームワーク全体概要](../../../design/010_framework_overview.jp.md)、§4.3；[Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§5）。
- 標準の部品は `FrameStack`（重ねる）・`Normalize`（`none`・`constant`・`running`）・`DropKeys`（経験の受入れで指定キーをデータと spec から除き、Frame と Replay に残さない。Perception では入力に残っている指定キーだけを除く）・`SetSpec`（spec の宣言を変え、値は通す）・`PrevAction`（直前の離散行動）・`Series`（任意の列の範囲）の 6 つである。並びは設定の宣言順に組み、各部品が自分に届いた spec を検査する。`running` の統計を更新するのは経験の受入れの依頼だけで、Perception を作る依頼は統計を読むだけである（出典: [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§3・§4）。
- 観測の `TensorSpec` は、値のスケール（`scale`。作る側か正規化がスケールを決めた `Scaled` と、正規化でそろえる連続値の `Unscaled`）と、先頭が stack 軸か（`has_stack_axis`）を宣言する。整数の dtype と離散のキーは `Unscaled` にできない（出典: [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§2）。
- Actor と ReplayBuffer の各ストアは、開始の印を使ってエピソードの外に出た位置を埋め、列ごとの相対範囲を切り出す。（出典: [設計 155](../../../design/155_lane_time_tensor_store.jp.md)、§2〜3）
- Frame は、Env の観測のうち Agent が残すキーに、Agent が足した情報を合わせた 1 行分である。受入れの出力には 1 つ以上のキーが要り、Env に無いキーや形・dtype の変更は認めず、spec には残るキーの Env の宣言を使う。除外したときは、キー名と 1 行あたりのバイト数を INFO に出す（出典: [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§2.3・§6.1）。
- 経験に `active` がある場合、観測の統計は有効な行だけで更新し、ReplayBuffer に渡す全行の現在と次の観測も Frame のキーに絞る（出典: [Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§6.3）。

## 成立の経緯

- 2026-06-09: 観測 sweep / 可視化の NN 呼び出しを TensorDictFunction に一本化する（出典: [ADR 0002](../../../adr/0002-tensordict-function-unify.md)、本文）。
- 2026-06-15: ReplayBuffer サンプリング + H2D を 1ステップ stale で先読みし GPU 学習と overlap する（AsyncLoader 方式）（出典: [ADR 0005](../../../adr/0005-sample-prefetch-stale-per.md)、本文）。
- 2026-07-01: VideoLogger 堅牢化 — ffmpeg 異常の fail-fast 検出 と コーデック `auto` 選択 RFD（出典: [RFD0025](../../../memo/done/0025_videolog_codec_auto_ffmpeg_guard_10rfd.md)、題・目的）。
- 2026-08-21: Conv2d 可視化「実Forwardトレース化」実装指示書（出典: [RFD0006](../../../memo/done/0006_conv2d_visual_trace_10rfd.md)、題・目的）。
- 2026-08-21: Device 転送共通部品 `anet/transfer.hpp` と PrefetchingReplayBuffer 適用 RFD（出典: [RFD0020](../../../memo/done/0020_device_transfer_common_part_10rfd.md)、題・目的）。
- 2026-08-21: ReplayBuffer PER priority 転送境界整理 RFD（出典: [RFD0021](../../../memo/done/0021_replay_per_priority_transfer_10rfd.md)、題・目的）。
- 2026-08-21: V2: 可視化層（metrics_image / HeatMap / 状態スイープ）の TensorDict 復旧 実装指示書（出典: [RFD0010](../../../memo/done/0010_image_metrics_v2_10rfd.md)、題・目的）。
- 2026-09-05: trace取得時のscalerの読み口と回帰を確認した（出典: [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md)、題・目的）。
- 2026-09-19: Actorごとのframe stackerの構築・同期を接続した（出典: [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md)、題・目的）。
- 2026-09-24: device文字列を解決するParseDeviceをtensor_utilにまとめた（出典: [RFD0070](../../../memo/done/0070_device_spec_auto_10rfd.md)、確定したD8）。
- 2026-09-27: ActionContext廃止に合わせstackerをActor私有としstacker側のAgent依存を除いた（出典: [RFD0083](../../../memo/done/0083_action_context_retire_10rfd.md)、確定した設計判断5・7）。
- 2026-10-21: scalarの読み口統一に合わせScaler群の値取得を接続した（出典: [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md)、§4.1 D1・§4.3 規約・ADR・コードから導いたこと）。
- 2026-11-11: 報酬スケーラの`use_auto_post_scale`、観測の正規化のrobust updateとSymLogの後処理という、既定のプロファイルで動く経路の計算をテストで固定した（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§1.1・§4 D3）。
- 2026-11-12: RNDのwhitenの統計に使うため、観測の正規化の部品（`ObservationNormalizer`）をcheckpointへ保存できるようにし、正規化の設定の値域を呼び出し側のキーで検証する関数を足した（出典: [RFD0116](../../../memo/0116_rnd_lifelong_novelty_10rfd.md)、§4 D5・D12・§5.6）。
- 2026-11-12: 画像の記録の設定（`metrics.image.[<tag>]`）の読み口が、項目の種類で使わない既知のフィールドも構築時に型付きで読む閉じたスキーマになり、同じtagの二重登録と観測の正規化の未知の後処理の種類を、WARNで流さずに止めるようにした（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§4 D7・§5.3・§5.5）。
- 2026-11-15: 報酬スケーラに、lane ごとの割引収益の標準偏差で割る種類（`dynamic_mode = return_std`）を足し、動的な種類の状態を checkpoint に保存するようにした（出典: [RFD0121](../../../memo/0121_extrinsic_intrinsic_value_decomposition_10rfd.md)、§5 D9・D16・§6.6）。
- 2026-11-16: 観測の正規化の部品に統計だけを更新する口を足し、累積の統計の部品のbatch方向の集計の式を替えた（出典: [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md)、§5.1 D4〜D7）。
- 2026-11-19: テンソル処理のファイルを基盤のライブラリ（`src/core/base`、ターゲット`anet-core-base`）へ移した（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D3・D4）。
- 2026-11-21: `ParseDevice`がキーの名前を必須で受け取り、文法の誤りの文面にそのキーと指定値を書くようにし、報酬スケーラ・観測の正規化・画像の記録のエラーとWARNが示す設定キーを完全キーにした（出典: [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md)、§5 D2・D8・§6.3）。
- 2026-11-22: RNDのpredictorの補助学習のrolloutをためるため、lane×時間のtensorをキーごとにためてlaneと時間の番号で読む汎用の置き場（`LaneTimeTensorStore`、機能グループ`tensor_store`）を足す仕様を決めた。フレーム積層の履歴とReplayの観測の置き場は載せ替えない（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§6.1 D2・D56・§8.4）。
- 2026-11-22: 観測の加工は、共通の口 Forwarder の並びとし、並びへの依頼は「何を渡して何が欲しいか」で名付ける（後に ADR 0094 で、並びが Forwarder を兼ねない形に改めた。出典: [ADR 0084](../../../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md)、本文）。
- 2026-11-22: TensorSpec に、値のスケールと stack 軸の 2 つの属性を持たせる（出典: [ADR 0085](../../../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md)、本文）。
- 2026-11-22: Perception の stack の対象のキーは、1 枚でも必ず stack 軸を持つ（後に ADR 0096 で、軸を足すのは使う側になった。出典: [ADR 0086](../../../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)、本文）。
- 2026-11-22: モードで使う設定キーが変わるときは、関心ごとのスコープに mode を置き、設定キーはモードの名前空間に持つ（`Normalize` の設定の形。出典: [ADR 0092](../../../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md)、本文）。
- 2026-11-22: 選んだモードや意図した休止で値が結果を変えない設定キーは、知らせずに値域だけを検証する（並びの部品の、選ばれていないモードの設定キーの扱い。出典: [ADR 0091](../../../adr/0091-config-keys-idle-under-chosen-mode-or-intended-pause-are-range-checked-not-notified.md)、本文）。
- 2026-11-23: 観測の加工（重ねる、正規化、キーを落とす）の定義を、設定で書く Forwarder の並びの 1 つにまとめ、Network の入力 spec と、行動選択・経験の受入れ・Sample・可視化をそこから作るようにした。共通の口・並び・標準の部品を新しい機能グループ `forwarder` に置き、値のスケールと stack 軸を spec の属性にし、forward の持ち帰りの器を `ForwardCapture` に改名して同じヘッダへ移した（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、題・§1.1・§6.3 D17〜D21・D24・D45・§6.4 D25・D26）。
- 2026-11-23: テストのタグで使う文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にそろえた（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D12・§9.6）
- 2026-11-24: Forwarder は依頼ごとに作り、作る側（並びと部品）は Forwarder を兼ねない（出典: [ADR 0094](../../../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md)、本文）。
- 2026-11-24: 重ねる枚数とキーの設定は Agent 全体に置き、Sample の束の spec は ReplayBuffer が答える（出典: [ADR 0095](../../../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md)、本文）。
- 2026-11-24: stack 軸の確保と、並びが成り立つことの確かめは、Forwarder の仕組みではなく使う側が受け持つ（出典: [ADR 0096](../../../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)、本文）。
- 2026-11-25: `forwarder.hpp` の公開の口を作り直し、実行するものを `Forwarder` の 1 つにして、並び（`ForwarderBuilder`）と部品は依頼ごとに Forwarder を作る側に限り、spec は依頼ごとに渡し、部品の種類は登録制にした。並びの決まりを外し、spec の宣言を変える部品 `SetSpec` を足し、図は作った Forwarder が答える形にした（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、題・§5.1 D1〜D10・§5.3 D19・§5.4 D22・D23）。
- 2026-11-25: Forwarder の並びは、全 block の未読キーを確かめ、次に値の型と値域、最後に並びで使える Forward の種類との組み合わせを確かめる。外部の工場と部品にもこの順を適用する（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§6.3・§6.7）。
- 2026-11-25: 方策ベースの学習の共通部品として、`LaneTimeTensorStore`に、たまっている範囲の全体を時刻×laneの形のまま複製せずに読む口（`GetAll`）を足した（出典: [RFD0209](../../../memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md)、§6.1・§7.7）。
- 2026-12-01 ProfiledValue の存在判定と scaler の変換・clip の共通部分を整理した（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§4・§7）。
- 2026-12-11: 直近の系列（観測と行動）の置き場を `LaneTimeTensorStore` を広げた 1 つのクラスにし、Actor ごとの実体と ReplayBuffer の保存が同じ口（書く、範囲で取る）を使う形と、要る範囲を並びの部品の設定に書いて出来た Forwarder が答える形を決めた。（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.1・§5.2。[ADR 0107](../../../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)）。
  - 実装では、Actor と ReplayBuffer の保存が `LaneTimeTensorStore` の範囲取得を共有する。（出典: [設計文書](../../../design/155_lane_time_tensor_store.jp.md)）
- 2026-12-12: 範囲の指定に、束での名前を足し、同じ列を、違う名前で、別々の範囲で取れる形にした。ReplayBuffer の、行動に付く info は、あとから足す列（`AddKey`。すでにある行は全 lane でゼロ、行を書くときに省ける）として同じ置き場に載せ、位置で読む口に、列を選ぶ呼び方を足す。（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.2 D21、§5.1 D46、§6.2）。
  - `MakeSeriesSpecs` と `Take` は束での名前を返す。`AddKey` はすでに書いた行をゼロで初期化する。（出典: [設計文書](../../../design/155_lane_time_tensor_store.jp.md)）
- 2026-12-13: 報酬スケーラの `Scale` に省略できる有効な行の引数を足し、統計・lane ごとの割引和・clip 率を有効な行だけで進められるようにした（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§4 D23・§6.7）。
- 2026-12-15: `DropKeys` が経験の受入れでもキーを落とし、Frame を Env の観測のキーの一部にする形を実装した。`DropKeys` で外すキーを Replay と Sample の束に積まず、Actor も device へ送らない（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§1.1・§4 D1・D5；[ADR 0110](../../../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md)、本文）。
- 2026-12-17: 置き場に、行ごとに行き先の lane を指定して、キーごとにまとめて足す口（`AppendRows`）を足し、1 行ずつ足す 単一行の追加 API を消す仕様を決めた。`TensorDict::CopyBatchItem` は、キー・形・型が写す先と違えば止める形にする。観測キーが数十個あると、lane の数 × キーの数だけ小さな tensor 操作を呼ぶのが遅いためである（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§1.1・§4 D1・D3・D20）。
- 2026-12-28: 受入れで値を読むキーと、経験に応じて統計を更新する条件を区別した。（出典: [RFD0236](../../../memo/0236_dqn_learner_realtime_10rfd.md)、§3.3・§3.4・§5.3）

## 選ばなかった形

- optional の読み取りを既定値ごと一本化する案は、呼び出し元ごとに初期値と下限が異なるため採らなかった（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§4・§7）。
- 重ねる枚数とキーを ReplayBuffer と FrameStack の両方で設定する案は不採用。同じ入力の設定元が二つになり、双方の一致を保つ必要が生じる（出典: [ADR 0095](../../../adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md)、Considered Options）。

- 低解像度動画をNVENC用にpaddingする形 — 先送り: 出力寸法と毎frame処理の複雑化に見合う実需要がない。再開条件: NVENCを強制維持する実需要が出たとき（出典: [RFD0025](../../../memo/done/0025_videolog_codec_auto_ffmpeg_guard_10rfd.md)、ゴール / 非ゴール）。
- ObservationPipelineクラスと専用ファイル・テストの追加 — 範囲外: 固定3段の観測加工はActor本体で満たせ、段の要件が揃う前のクラス化は作り直しになる。再開条件: 段の要件が揃う後続の観測パイプラインRFDで導入する。（出典: [RFD0083](../../../memo/done/0083_action_context_retire_10rfd.md)、複雑さ監査）。→ RFD0161 で、クラス 1 つではなく、Forwarder の並びとして採用（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.4 D25・§6.6）。
- 累積の統計の部品のbatch方向の集計の式を替えない形と、RNDだけが使う集計の口を足す形 — 不採用: 替えないと計算deviceがCPUの構成に遅い行が残り、口を分けても、その行を通るのは出荷の設定ではRNDだけで経路が二重になる（出典: [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md)、§5.1の退けた案）。
- 累積の統計も計算deviceに置く形 — 不採用: 得が合流と転送の0.083 msにとどまり、診断値を読むたびの同期と、推定器の写しの作りに触ることになる（出典: [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md)、§5.1 D8）。
- 統計つきの正規化に、平均と標準偏差の写しを持たせない形 — 不採用: 別モデルの検討が推したが、開発者が、写しを作る時点と置き場の決まりを書いて入れると選んだ（出典: [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md)、§5.1 D5・退けた案）。
- 報酬スケーラのWARNと、DefaultDQNAgentの経路での後処理の種類の検証を、テストの空白の片づけで直す形 — 範囲外: RFD0117の範囲（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§7）。→ RFD0117 で採用。未知の後処理の種類を構築時の検証で止める（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§5.5）。
- 汎用の置き場を作らず、RNDの中だけでintakeごとの観測を並べて持つ形 — 不採用: ためる仕組みを汎用にして共通化する開発者の指示による。部品と契約と受入は要らなくなるが、あとで載せ替える先が無い（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§6.4）。
- フレーム積層の履歴やReplayの観測の置き場も、同じRFDで新しい置き場の部品に載せ替える形 — 範囲外: 全RunのActorの毎step、Pushと抽出に触る。課題に残した（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§6.4・§1.4）。 → RFD0142 で採用（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.1 D1・D9）
- 置き場の部品を`tensor_util`か`stacker`の機能グループに入れる形 — 不採用: `tensor_util`に状態を持つ置き場を入れると関心が混ざり、`stacker`に入れると、載せ替えのときにReplayがフレーム積層のヘッダを読む向きになる（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§8.4）。
- 並びが Forwarder を兼ね、依頼なしで spec を答える形 — 不採用: 責務が 2 つになり、どの依頼の spec かが決まらない（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。
- 並びの決まり（`FrameStack` は先頭に 1 つ、`Normalize` は 1 つまで）を残す形 — 不採用: 設定で自由に並べられる仕組みに、並べ方の決まりは要らない（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。
- 束の spec や、重ねる枚数とキーを、並びが答える形 — 不採用: 束を作るのは ReplayBuffer である（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。
- 重ねる設定を、並びの部品か、ReplayBuffer の設定に置く形 — 不採用: 行動選択と ReplayBuffer の両方が使う設定なので、Agent 全体の 1 か所に置く（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。 → RFD0142 で採用（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.2 D20（並びの部品の設定に置く））
- 図を、並び（`ForwarderBuilder`）が描く形 — 不採用: 作る側に、作ったものの情報を書かせることになる（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。
- 重ねるのを、並びの外へ出す形（呼び出し元が重ねてから、並びに通す） — 不採用: Forward の種類は 2 つで済み、開始の印も並びに入らないが、重ねる位置を、設定の並びで書けなくなる（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6、§5.2 D13）。 → RFD0142 で採用（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.2 D17・D19）
- spec の宣言を変える部品（`SetSpec`）から、当てる Forward の種類を絞る口を外す形 — 不採用: 絞ると、行動選択と Sample で正規化する対象がずれる設定が書けるが、宣言を変える手段を先に用意しておく考え方で、開発者が残すと選んだ（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6、§5.3 D19）。
- Network を `SpecForwarder` にする形 — 先送り: 出力の spec を導くには、Head まで仮の forward を通すことになる。再開条件: 出力の spec を使う側が出たとき（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§2 の NG5）。
- 観測の加工の定義を持つクラス 1 つから、各経路が部品を取り出して並べる形 — 不採用（却下）: 部品が増えるたびに、取り出す口と呼ぶ側の両方が変わる（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.6；[ADR 0084](../../../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md)、Considered Options）。
- 観測に情報を足す部品も含めて、全部を設定の並びで書く形 — 不採用: 機能は有効なのに並びにその入力が無い、という食い違いが書ける。何の情報が入るかはアルゴリズムの設定が決め、並びはどういう形で入るかだけを組む（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.1 D3・§6.6）。
- 保存するとき用の逆方向の変換の口も持つ形 — 先送り: ReplayBuffer には加工前の Frame を入れ、読む側が同じ並びを順に当てるので、戻す処理が要らない。再開条件: ReplayBuffer に入れる形を加工する要求か、行動の側を並びで加工する要求が出たとき（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.1 D6；[ADR 0084](../../../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md)、Considered Options）。 2026-12-15 に、外すキーを保存しない要求が出たが、キーを落とすだけなら受入れ（順方向）の出力がそのまま保存する形になるので、作らないままにした。ReplayBuffer に入れるのは、加工前の Frame から受入れの出力に変わった（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§6.7；[ADR 0110](../../../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md)、Considered Options）。
- 並びへの依頼を、呼ぶ側の状況（行動選択・push・Sample・可視化）で名付ける形、依頼ごとに別の名前の口を作る形 — 不採用（却下）: 呼ぶ側の都合の名前で頼む中身を表さず、口を分けると Network と違う形になる（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.6；[ADR 0084](../../../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md)、Considered Options）。
- 観測の正規化の統計を並びの外で Agent が持つ形、Agent が並びから `Normalize` を探して統計の更新を直接呼ぶ形 — 不採用: 1 つの正規化を並びの位置と Agent の統計の 2 か所で表すことになり、後者は Agent が部品の種類を知る（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.4 D40・§6.6）。
- 正規化を、定数の部品と統計つきの部品に分け、素通しは並びに書かない形 — 不採用: 統計を持つ部品が 2 種類になり、素通しのときメトリクスの鍵が未知の鍵になる（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.4 D43・§6.6）。
- 新しいクラスを、口・並びの仕組み・部品の 2 つか 3 つの機能グループに分ける形 — 不採用: 使う側も作る側もヘッダを 1 つ読めば足りる、というフレームワークの方針に合わない（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.3 D45・§6.6）。
- device への転送を部品にして並びに書く形 — 不採用: 転送の位置が口ごとに違い、部品は渡された Tensor のある device の上で動く（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.6）。
- N-step のキューを、stack の履歴とまとめる形 — 不採用: 持つものも見る向きも違い、接点は Sample が obs と next_obs に同じ並びを当てることだけである（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.6）。
- 統計つきの正規化を成立させること（統計の読み書きの競合、checkpoint、評価だけの Run での統計の凍結） — 範囲外: 別の関心で、出荷設定は素通しである。再開条件: 統計つきの正規化を使う構成を足すとき（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§2 の NG2・§15）。
- 正規化の部品の内部の整理（定数がキー共通の 1 組であることなど） — 範囲外: 観測の加工の定義を 1 か所にする目的には要らない。再開条件: 形の違う float のキーが複数ある構成で、統計つきか定数の正規化を使うとき（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§2 の NG4・§15）。
- 部品が、求める入力の spec を申告する形 — 不採用: 実際に渡すものの spec を依頼ごとに渡すほうが筋で、申告の仕組みが増える（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6）。 → RFD0142 で採用（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.2 D13・D14）
- 依頼の種類を、RL に依らない層の列挙のままにする形 — 不採用（却下）: 種類を足すたびに汎用の層を変え、RL の概念がその層に残る（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6；[ADR 0094](../../../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md)、Considered Options）。
- stack 軸の確保を、`FrameStack` の部品か専用の部品で行う形 — 不採用（却下）: RL の側の決まりを Forwarder の仕組みに持たせることになる（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.6；[ADR 0096](../../../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)、Considered Options）。
- 単一 Tensor の可視化 API を辞書へのアダプターで残す — 不採用: 従来の呼び方では複数の観測キーを運べず、固定するキーと変化させるキーを同時に渡せない（出典: [ADR 0002](../../../adr/0002-tensordict-function-unify.md)、Considered Options）。
- テストのタグや検証資材だけ旧い呼び名を残す形 — 不採用: 現行のテストと参照手順に旧名が残り、同じ変更の参照が分かれる（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D9・D12）
- 置き場を読む側の仮想の基底を置く形、Forwarder の部品が置き場を直接読む形 — 不採用: 実装が 1 つのあいだは基底が渡すだけの層になり、部品が読むとロックと基準点の決め方が部品に漏れる（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.1 D11）。
- 範囲を、置き場の列ごとに 1 つに限る形（同じ列を違う範囲で求めると、構築のとき ERROR にする） — 不採用: 既定の `FrameStack` が観測の全キーを求めるので、観測のキーを、別の範囲で並べて取れない。範囲の指定に、束での名前を足した（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.2 D21、§5.8）。
- 統計を更新せずに Frame を作る依頼の種類（Forward の種類）を足す形 — 先送り（却下）: 部品ごとに分岐が要り、公開ヘッダが変わる。使う側が、受入れの Forwarder の出力のキーで観測を絞れば足りる。再開条件: 受入れで値を変える部品が要るようになったとき（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§4 D5・§10 の 2；[ADR 0110](../../../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md)、Considered Options）。
- `DropKeys` に「Frame に残して Perception だけで落とす」モードを足す形 — 先送り（退けた）: 使う構成が無い。外すキーを Perception の側で読む部品の設定（`Series` の `input_key` など）は、Perception の構築で止める。部品が無いキーを黙って飛ばす形は、黙って何もしない設定を作るので採らない。再開条件: 外すキーの履歴だけを残す構成が要るようになったとき（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§4 D19・§10 の 2）。
- Frame の spec を、受入れの Forwarder の出力の spec そのものにする形 — 不採用（退けた）: `SetSpec` が受入れで `scale` の宣言を変えると、Perception の正規化が変わる（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§4 D2・§10 の 2）。
- 観測キーを外す場所を、Env の側、lane を振り分ける側、Network が bind しないキーを自動で外す形にする — 不採用（退けた）: Env の側はほかの Agent がそのキーを読み、振り分ける側は子ごとに spec を作り替える仕組みが要り、自動で外す形は暗黙の動きで並びの部品が読むキーも数えることになる（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§1.3 NG2・§10 の 2；[ADR 0110](../../../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md)、Considered Options）。 → 全キーで構築後、不要と答えたキーを受け渡しから外す形を [RFD0236](../../../memo/0236_dqn_learner_realtime_10rfd.md) §5.3 で採用。
- 有効な行だけを抜き出して報酬スケーラに渡す形 — 不採用: `return_std` が lane ごとの割引和を持ち、行の数が lane の数であることを求める（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§4 D23）。
- 全 lane の行を受け取る `Append` に、有効な lane の印を足す形 — 不採用（退けた）: 内的報酬の rollout の端数の行は、足す行の番号と lane の番号が合わないので載らず、単一行の追加 API を消せない（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§4 D1・§10 の 2）。
- まとめて足す口に、渡した行のうちどれを使うかの番号も渡す形 — 不採用（退けた）: 行を抜き出さずに済むが、抜き出しが要るのは一部の lane が無効なときと打ち切りの行だけで、無効な行を作る側はまだいない（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§10 の 2）。

## 変えるときの条件

- 明示した値と配下の設定の有無を分け、呼び出し元の既定値と clip 無効時の診断値を保つ（出典: [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md)、§1.3・§4・§7）。
一般の条件は[リファクタリング観点](../../../quality/refactor.md)の「ガードレール」、テストの充足は[定点統計](../../../../reports/stats/trend.md)の「テスト充足」を見る。

- H2DとLearner streamを安全につなぐeventのrecord/waitを維持し、性能改善のために消さない（出典: [RFD0020](../../../memo/done/0020_device_transfer_common_part_10rfd.md)、Context / Problem Statement）。
- 観測加工の変更では、Actor と Sample の Perception を episode 境界でも一致させる。GridMaze・LunarLander・DropMerge・Atari の全4環境で、変更前後とも同じ seed と `backend.$=backend.@deterministic` を指定する。両側の `backend.deterministic_algorithms` と `backend.cudnn_deterministic` がともに `true` であることを確認し、学習 Run の scalar と trace を照合する（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、D34・D35・§9）。
- 読み口と配線の整理でmetrics出力・定義レコード・WARN・fail-fastの文言と時機を変えない。同seed・決定的モードの短Runでchecksum・defs・WARNを比較する（出典: [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md)、§4.1 D3・§8 1）。
- 小さなリファクタリングとテストの追加の前後で、RFD0098の検証資材の短いRun（4環境、seed 1、決定的モード）を流し、時間と資源のtagを除く全scalarの点を一致させる（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§4 D8・§6 A7）。
- ファイルの置き場やライブラリを移すときは、着手前に保存した実行体と、RFD0128 §6.4の前後比較の組（seed 1本、決定的なbackend）で、全scalarの点、設定の記録、ログのWARNとERRORの行の一致を確かめ、テストのケースの数を前後でそろえる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D24・§6 C3・S3-6）。
- `LaneTimeTensorStore`に、上限に達したら古い時間から上書きする書き方を足すときは、作るときに選ぶ形にし、上限を超えたらERRORにする今の契約を選んだ使い手の動きを変えない（出典: [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md)、§8.5）。
- 累積の統計の部品の集計の式を変えるときは、全要素の集計の行（報酬スケーラが通る）を動かさず、新しい経路とCPU・倍精度の参照の計算の差を単体テストで確かめる（観測の統計の平均と標準偏差が相対1e-4以内）（出典: [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md)、§5.1 D7、§7の5）。
- Forwarder の公開の口を変えるときも、4 環境・同じ seed・決定的なバックエンドの Run で、scalar と trace の全レコードの一致を確かめる（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§7 の「等価性の比べ方」）。
- 行動選択・Sample・可視化の 3 つの Perception の出力の spec を、同じに保つ（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.4 D21）。
- 部品の中身（正規化の式と統計の持ち方、重ねる履歴の持ち方、キーを落とす動き）、ReplayBuffer の重ね直しの方式、1 枚のとき ReplayBuffer が stack 軸を付けずに返す動きは変えない（Rainbow が同じ ReplayBuffer を 1 枚で使う）。変えるときは別の RFD にする（出典: [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§2 の NG1・NG4；[RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§2 の NG5）。 キーを落とす動きは [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md) で変更した（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§6.7）。
- メトリクスの鍵 `obs_norm.*` の読み口を変えない（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.4 D25・D40；[RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md)、§5.5 D30）。
- 先読み中の Sample と予約済みの Push を完了させてから優先度の更新を渡す。先読みを変更したときも、同時に保持する future は最大1件とし、worker の例外を回収できる順序を保つ（出典: [ReplayBuffer](../../../design/150_replay_buffer.jp.md)、§6.2）。
- テストのタグを改名する場合は、タグを指定する手順も追随させ、既定のテストを途中の変更でも実行できることを確かめる（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§6 D4・§9.6）
- 置き場を読む側の基底は、置き場の実装が 2 つ目になったときに足す。束に有効かどうかの列を添えるのは、LSTM で系列がエピソードの終わりをまたぐときである。別の名前で取った列に、もとの列の正規化の統計を当てる仕組みは、統計つきの正規化の構成で、浮動小数の観測を別の名前で取る使い手が出たときに足す（出典: [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md)、§5.6）。
- 経験の受入れ（`FrameWithStatsUpdate`）の部品は、キーを落とすだけで値を変えない。Actor・可視化・行ごとのフラグがある経験が受入れの出力のキーで観測を絞る形がこれに頼る。構築で spec を、組み込みの部品の値をテストで確かめる（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§4 D5・D16）。
- 受入れの出力に Env の観測の全キーが残る構成（組み込みの部品で組むなら `DropKeys` を書かない構成）では、Frame の spec を Env の観測の spec と同じに保ち、出荷の 4 環境・同じ seed・決定的なバックエンドの Run で scalar と trace の全レコードの一致を確かめる（出典: [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)、§8 A10）。
- 報酬スケーラの有効な行の引数を省略したときは、今と同じ計算に保つ（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§4 D23）。
- 置き場への書き込みは、書いた lane だけの時刻を進め、後から足した列を省いた行はゼロにし、ERROR のときは行も時刻も変えない（出典: [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md)、§4 D8・§6.1・§6.6）。
- 受入れの出力で落とすキーでも、それより前の正規化が値を取得することがある。並び順と各位置の入力仕様を見て、構築後の観測から省けるかを確かめる。（出典: [RFD0236](../../../memo/0236_dqn_learner_realtime_10rfd.md)、§3.3・§3.4・§5.3）

## 外の事例

- PyTorch には複数の転送を最後にまとめて待つ例がある。ページ固定した CPU の入力を転送中に上書きすると、GPU に届く値が変わり得る。入力転送の直後に記録した CUDA イベントの完了を待てば、後続の推論中でも入力を再利用できる。CPU へ戻す結果は、そのコピーの完了後に読む（出典: [CPU から CUDA へ非同期転送した入力の再利用](../../../../reports/notes/cuda_transfer_completion.md)、入力の転送完了を待つ範囲）。
- TorchRL の TensorDict は先頭の batch shape を共有する tensor を格納し、batch 軸の indexing と reshape を全要素へ一括して適用する（出典: [Survey: TorchRL の設計と現状 ― Transforms、実装の参考、実験結果の比較元](../../../../reports/survey/torchrl_survey_2026-11-20.md)、2. 設計の全体像「2.2 TensorDict と TensorDictModule」）。
- frame stack と 1 フレーム＋再帰（LSTM など）の比較は出典ごとに比べ方が違う。DRQN は Atari 9 本で系統的な差なし、R2D2 は 4 フレーム＋LSTM が 4 フレームの FF を中央値で上回り、NGU・MEME は frame stack をやめた構成を使う（出典: [RNN 系のサーベイ](../../../../reports/survey/rnn_family_rl_survey_2026-12-02.md)、§4.9）
- Reverb の TrajectoryWriter は、同じ履歴から列ごとに異なる長さを参照できる。（出典: [行動選択の履歴と Replay の保存](../../../../reports/notes/recent_history_and_replay_storage.md)、§2）

## 関係

- 設計: [ReplayBuffer](../../../design/150_replay_buffer.jp.md)、§2.2・§2.3・§3、[Forwarder と Perception](../../../design/135_forwarder_and_perception.jp.md)、§1〜§5。
- ためた経験の全体の読み出し（`GetAll`）: [方策ベースの学習の共通部品](../../../design/115_on_policy_learning.jp.md)、§5。部品の全体の決まりは[321 Agent 共通基盤](321_agent_core.md)。PPO系のrolloutの蓄積は[PPO系Agent](../../../design/230_ppo_agents.jp.md)、§6.1。
- 拡張点: [ANETフレームワーク全体概要](../../../design/010_framework_overview.jp.md)、§4.3。
- ユーザーガイド: [Run実行ガイド](../../../design/020_user_guide_run.jp.md)。
- 含まれるアプリケーション: なし。
- 置き場とテストの参照範囲: [ソース配置とライブラリの境界](../../../design/011_source_layout.jp.md)、「ライブラリとアプリ」「テスト」。
- 系列の保持と読み出し（出典: [設計 155](../../../design/155_lane_time_tensor_store.jp.md)、§1〜4）

## ファイル

点検が作り直す。手で直さない。

- [forwarder.hpp](../../../../src/core/base/include/anet/forwarder.hpp)
- [image.hpp](../../../../src/core/base/include/anet/image.hpp)
- [scaler.hpp](../../../../src/core/base/include/anet/scaler.hpp)
- [tensor_check.hpp](../../../../src/core/base/include/anet/tensor_check.hpp)
- [tensor_store.hpp](../../../../src/core/base/include/anet/tensor_store.hpp)
- [tensor_util.hpp](../../../../src/core/base/include/anet/tensor_util.hpp)
- [transfer.hpp](../../../../src/core/base/include/anet/transfer.hpp)
- [forwarder.cpp](../../../../src/core/base/src/forwarder.cpp) / [forwarder_test.cpp](../../../../src/core/base/src/forwarder_test.cpp)
- [image.cpp](../../../../src/core/base/src/image.cpp) / [image_test.cpp](../../../../src/core/base/src/image_test.cpp)
- [scaler_test.cpp](../../../../src/core/base/src/scaler_test.cpp)
- [scaler_impl.cpp](../../../../src/core/base/src/scaler_impl.cpp) / [scaler_impl.hpp](../../../../src/core/base/src/scaler_impl.hpp)
- [tensor_check.cpp](../../../../src/core/base/src/tensor_check.cpp)
- [tensor_store.cpp](../../../../src/core/base/src/tensor_store.cpp) / [tensor_store_test.cpp](../../../../src/core/base/src/tensor_store_test.cpp)
- [tensor_util.cpp](../../../../src/core/base/src/tensor_util.cpp)
- [transfer.cpp](../../../../src/core/base/src/transfer.cpp)

## RFD の一覧

点検が作り直す。手で直さない。

- [RFD0069](../../../memo/done/0069_metrics_trace_channel_10rfd.md) — メトリクス trace チャネル: 統計（scalar）とは別に「1 件 = 1 レコード」を識別子付きで出す
- [RFD0070](../../../memo/done/0070_device_spec_auto_10rfd.md) — PRD 070: device 指定の auto 対応とキー体系統一
- [RFD0094](../../../memo/done/0094_evalpanel_step_history_10rfd.md) — Evaluation Trace — EvalPanel の遷移を step trace として表で見て、その時点を再生する PRD
- [RFD0116](../../../memo/0116_rnd_lifelong_novelty_10rfd.md) — RND による一生の新しさだけの腕（内的報酬の第一の腕）暫定 RFD
- [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md) — RFD0117: WARN の意味の線引きと、読まれない設定の検出 RFD
- [RFD0121](../../../memo/0121_extrinsic_intrinsic_value_decomposition_10rfd.md) — 外的と内的の価値の分解（Q を外的報酬と内的報酬の 2 つの Head で学ぶ） RFD
- [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md) — RFD0122: 小さなリファクタリングとテストの空白をまとめて片づける
- [RFD0127](../../../memo/0127_eval_trace_intrinsic_reward_columns_10rfd.md) — Evaluation Trace で RND の内的報酬を見る（統計を変えない採点と step 診断の鍵）RFD
- [RFD0130](../../../memo/0130_rnd_estimate_statistics_perf_10rfd.md) — RFD0130: RND の採点の統計の区間を軽くし、2 つの統計方式を型で分ける RFD
- [RFD0142](../../../memo/0142_agent_prev_action_obs_10rfd.md) — 直近の系列の置き場の統一と、直前の行動を Perception に足す部品
- [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md) — 観測パイプライン（観測加工の定義と spec の一元化）と強制行動の `MakeAction` 入力化 暫定 RFD
- [RFD0182](../../../memo/0182_source_layout_10rfd.md) — ソース配置の見直し（置き場の規則、Agent の系統ごとのライブラリ、DQN のファイル分割、テストの参照範囲）RFD
- [RFD0191](../../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md) — RFD0191: RND の設定を段階ごとに組み替え、誤差で割らない内的報酬の式と、ためてからエポックで学ぶ predictor の補助学習を足す（Burda らの形へ寄せる） RFD
- [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md) — RFD0194: エラー・WARN・INFO が示す設定キーを完全キーにする（device の二重の fatal、指標名、用語の不整合 6 件を含む）
- [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md) — RFD0195: 文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にし、今使っている場所をすべて移す PRD
- [RFD0200](../../../memo/0200_forwarder_public_interface_rework_10rfd.md) — forwarder.hpp の公開の口の作り直し（作る側と作られるものを分け、spec を依頼ごとに渡す） RFD
- [RFD0209](../../../memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md) — RFD0209: PPO 系（方策ベースの Agent の系統）と、方策ベースの学習に要る core の共通部品
- [RFD0210](../../../memo/0210_runner_metrics_core_refactors_10rfd.md) — RFD0210: Runner・メトリクスの宣言・Env 基盤の、挙動を変えない整理 10 件（設定の記録のファイル名、RunManager と EvalRunner の分割、episode group の対応、メトリクスの宣言の語と定義、Evaluation Trace の列、probe、観測のキー、テストの文字列）
- [RFD0211](../../../memo/0211_nn_config_env_refactors_and_tool_tests_10rfd.md) — RFD0211: NN と設定の部品・Env 個別の、挙動を変えない整理と、道具のテストの追加（Network の走査、SN の式、重みの写し、ProfiledValue の有無、報酬の変換と clip、DropMerge の Step と統計、BTR 変換・Optuna・Viewer のテスト）
- [RFD0212](../../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) — RFD0212: DQN の Actor・Learner・Replay・RND の、挙動を変えない整理（UQE の問い合わせと探索、行動側の診断の読み出し、Actor の設定の分け方、RND の方式の分岐、合わせた Q、分解の目標値、窓の規則と PER の鍵）
- [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) — RFD0225: BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる
- [RFD0226](../../../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md) — RFD0226: DropKeys で外す観測キーを、経験の受入れで Frame から外し、Replay に積まない
- [RFD0228](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md) — RFD0228: 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える
- [RFD0236](../../../memo/0236_dqn_learner_realtime_10rfd.md) — RFD0236　DQN の観測転送・行対応表と Learner ごとの経験作成

## 課題

issueの道具（`wiki_support.py maps`）が作り直す。手で直さない。

<!-- issues:begin -->
| ID | 状態 | WSJF | 待ち | 対象 | 工程 | 領域 | 分類 | 種類 | RFD | AIの判定 | 課題 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [issue-20261227-35508f](../../../management/issues/issue-20261227-35508f.md) | 未着手 | 7.0 | — | 文書 | 監査 | 324_dqn, 314_tensor | アルゴリズム | 不整合 | — | 未確認 | 用語集の実空間Q値が、TBO を逆変換すると環境報酬の単位に戻ると読める |
| [issue-20261227-4f3aac](../../../management/issues/issue-20261227-4f3aac.md) | 未着手 | 6.5 | — | コード | 監査 | 317_metrics, 318_rl_core, 314_tensor | 学習基盤 | 不具合 | — | 未確認 | 時系列ヒストグラムの出力を止めても学習のたびに全件を採取し続け、保持するメモリが増え続ける |
| [issue-20261227-b2b70f](../../../management/issues/issue-20261227-b2b70f.md) | 未着手 | 6.5 | — | コード | 監査 | 314_tensor, 324_dqn | 基盤 | 不具合 | — | 未確認 | DQN の初期割引率が 1 のとき、自動で決まる報酬倍率が 0 になり Q の学習から外的報酬が消える |
| [issue-20261213-ca9b61](../../../management/issues/issue-20261213-ca9b61.md) | 未着手 | 6.0 | — | 文書 | 監査 | 314_tensor | 基盤 | 不整合 | — | 残件有り | 設計155の GetAll の説明から空のときの例外と保存領域を再利用した後の扱いが抜けている |
| [issue-20261225-3f42ba](../../../management/issues/issue-20261225-3f42ba.md) | 未着手 | 6.0 | — | 文書 | 監査 | 314_tensor, 318_rl_core | 学習基盤 | 不整合 | — | 残件有り | CONTEXT.md の Forwarder・履歴開始の説明が、系列ストアが行ごとの履歴を持つ今の形と合わず、系列ストアの項も無い |
| [issue-20261227-42de5a](../../../management/issues/issue-20261227-42de5a.md) | 未着手 | 6.0 | — | 文書 | 監査 | 314_tensor, 324_dqn | 学習基盤 | 不整合 | — | 未確認 | ADR 0086 の注記が重ねる枚数の設定元と 1 枚分の stack 軸を足す場所を ADR 0107 より前の形で説明している |
| [issue-20261225-820697](../../../management/issues/issue-20261225-820697.md) | 未着手 | 5.0 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 残件有り | RND の観測の正規化で外れ値の除外を有効にすると、画像の観測では最初の外れ値で Run が止まる |
| [issue-20261227-4cd75a](../../../management/issues/issue-20261227-4cd75a.md) | 未着手 | 5.0 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | TensorDict のキーごとに分割する軸の長さが違うと、Unbind が範囲外を読むか末尾を捨てる |
| [issue-20261225-6c3a59](../../../management/issues/issue-20261225-6c3a59.md) | 未着手 | 4.0 | — | コード | 監査 | 314_tensor, 317_metrics | 学習基盤 | 不具合 | — | 残件有り | HeatMap 型の画像メトリクスが flags・image_width・image_height を捨て、MeanMode と書いた PER の優先度の図を合計で描く |
| [issue-20261225-8b0003](../../../management/issues/issue-20261225-8b0003.md) | 未着手 | 4.0 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 残件有り | 定数の観測の正規化では成立しない統計（obs_norm.count など 4 つ）が、NaN でなく 0 と記録される |
| [issue-20261227-e5f4a5](../../../management/issues/issue-20261227-e5f4a5.md) | 未着手 | 4.0 | — | コード | 監査 | 317_metrics, 318_rl_core, 314_tensor | 学習基盤 | 不具合 | — | 未確認 | CPU で行動別の Q 値を選んだヒートマップに別の行動の値が混ざる |
| [issue-20261227-f0fa2e](../../../management/issues/issue-20261227-f0fa2e.md) | 未着手 | 4.0 | — | コード | 監査 | 314_tensor, 317_metrics | 基盤 | 不具合 | — | 未確認 | 動的な報酬スケーラが 2 件集めるまで、実際の倍率が違っても reward_scaler.scale に 1 を返す |
| [issue-20261225-38f791](../../../management/issues/issue-20261225-38f791.md) | 未着手 | 3.5 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 残件有り | 報酬スケーラが clip_range・epsilon・reference_q_std の値域を検査せず、0 や負の値で報酬が全部 0 か NaN になる |
| [issue-20261227-4d0736](../../../management/issues/issue-20261227-4d0736.md) | 未着手 | 3.5 | — | 文書 | 監査 | 314_tensor, 324_dqn | 学習基盤 | 不整合 | — | 未確認 | 設計 135 の Series 設定表に行動列の名前と観測キーの衝突で構築を拒む条件が無い |
| [issue-20261227-a2d617](../../../management/issues/issue-20261227-a2d617.md) | 未着手 | 3.5 | — | コード | 監査 | 314_tensor, 317_metrics, 318_rl_core | UI | 不具合 | — | 未確認 | Conv2d の画像倍率を 0 にすると録画対象でも画像が 1 枚も出ず、配置の JSON だけが残る |
| [issue-20261227-a2fe2c](../../../management/issues/issue-20261227-a2fe2c.md) | 未着手 | 3.5 | — | 文書 | 監査 | 324_dqn, 314_tensor | 学習基盤 | 不整合 | — | 未確認 | 設計 135 が DQN の Actor の初回照合と履歴への書き込みを全構成で行うように説明している |
| [issue-20261201-e77032](../../../management/issues/issue-20261201-e77032.md) | 未着手 | 3.0 | — | コード | 監査 | 324_dqn, 314_tensor | 学習基盤 | リファクタリング | — | 残件有り | RND の rollout 抽選で各サンプルの通し番号を分解して直後に同じ番号へ戻している |
| [issue-20261225-8e070d](../../../management/issues/issue-20261225-8e070d.md) | 未着手 | 3.0 | — | コード | 監査 | 314_tensor | 基盤 | リファクタリング | — | 残件有り | 汎用の ForwarderBuilder が RL の依頼の種類の名前を見て、系列の範囲を部品に聞くかどうかを決めている |
| [issue-20261227-16495e](../../../management/issues/issue-20261227-16495e.md) | 未着手 | 3.0 | — | コード | 監査 | 326_ppo, 314_tensor | 学習基盤 | 不整合 | — | 未確認 | PPO の初回の経験で value だけを別の device に置くと、後から渡した正常な経験で止まる |
| [issue-20261103-9df5c5](../../../management/issues/issue-20261103-9df5c5.md) | 未着手 | 2.7 | — | コード | RFD | 318_rl_core, 110_runner_app, 314_tensor | 学習基盤 | 不具合 | [RFD0146](../../../memo/0146_notifier_scoped_detach_10rfd.md) | 残件有り | Notifier::AttachScoped の Detach 契約修復 — wrapper ハンドルを返す |
| [issue-20261227-18945e](../../../management/issues/issue-20261227-18945e.md) | 未着手 | 2.7 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | 観測の外れ値を除く設定で NaN を含む行が統計に入り、続く有限の観測も正規化できなくなる |
| [issue-20261113-b96b2c](../../../management/issues/issue-20261113-b96b2c.md) | 未着手 | 2.3 | — | コード | RFD | 324_dqn, 314_tensor | 学習基盤 | 機能改善 | — | 残件有り | 観測の正規化の統計が checkpoint に保存されず、統計を使う構成では checkpoint 引き継ぎのたびに 0 から始まる |
| [issue-20261217-d0a575](../../../management/issues/issue-20261217-d0a575.md) | 未着手 | 2.3 | — | コード | その他 | 314_tensor | 基盤 | 不具合 | — | 残件有り | 観測の正規化の running が 32 ビットの入力を前提にし、16 ビットの観測では Release で結果がずれ、Debug では止まる |
| [issue-20261227-3c8084](../../../management/issues/issue-20261227-3c8084.md) | 未着手 | 2.3 | — | コード | 監査 | 317_metrics, 314_tensor, 318_rl_core | 学習基盤 | 不具合 | — | 未確認 | Atari の uint8 観測を画像メトリクスで全要素取得すると Release では全要素を 0 として扱う |
| [issue-20261227-869c2b](../../../management/issues/issue-20261227-869c2b.md) | 未着手 | 2.3 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | 系列ストアの 2 列を GetAll のビューで入れ替えると、Append と ReplaceLane が両列に同じ値を書き込む |
| [issue-20261103-785e68](../../../management/issues/issue-20261103-785e68.md) | 未着手 | 2.0 | — | コード | RFD | 315_nn, 318_rl_core, 321_agent_core, 324_dqn, 319_gui, 320_env_core, 314_tensor, 312_util, 110_runner_app, 322_env_individual, 325_muzero | 開発 | リファクタリング | [RFD0169](../../../memo/0169_outside_core_extension_layout_10rfd.md) | 残件有り | anet-core の外で実装する拡張点とコード配置の規約 |
| [issue-20261122-258ef8](../../../management/issues/issue-20261122-258ef8.md) | 未着手 | 1.2 | — | コード | RFD | 321_agent_core, 324_dqn, 314_tensor | 学習基盤 | 不具合 | — | 残件有り | 統計つきの観測の正規化で、Actor が Agent の排他の外で統計を読み、学習と並んで走る評価の Actor で読み書きが競合する |
| [issue-20261116-cc5942](../../../management/issues/issue-20261116-cc5942.md) | 未着手 | 1.1 | — | コード | その他 | 318_rl_core, 321_agent_core, 314_tensor, 324_dqn | 学習基盤 | 性能改善 | — | 残件有り | 同じデータを何度もdevice間で転送している箇所を洗い出して減らす（Replayのobsとnext_obsの重なるフレーム、RNDの採点とActorが別々に送る観測など） |
| [issue-20261111-d1d12b](../../../management/issues/issue-20261111-d1d12b.md) | 未着手 | 1.0 | — | コード | 監査 | 321_agent_core, 315_nn, 318_rl_core, 317_metrics, 316_config, 312_util, 313_profiling, 314_tensor, 322_env_individual, 110_runner_app | 学習基盤 | リファクタリング | — | 残件有り | 今は起こさないリファクタリング候補 16 群を暫定で 1 件にまとめた（手を付けるときに群ごとに分けて起票し直す） |
| [issue-20261122-d9499f](../../../management/issues/issue-20261122-d9499f.md) | 未着手 | 1.0 | — | コード | RFD | 316_config, 324_dqn, 314_tensor, 315_nn | 基盤 | 機能改善 | — | 残件有り | 見直したあとの設定の形と通知の決まりに沿わない設定キーと通知が、RND の外に残る（全体は調べていない） |
| [issue-20261103-f40ae8](../../../management/issues/issue-20261103-f40ae8.md) | 未着手 | 0.9 | — | コード | RFD | 317_metrics, 314_tensor, 318_rl_core | UI | 性能改善 | [RFD0056](../../../memo/0056_timehistogram_fine_grid_10rfd.md) | 残件有り | TimeHistogram fine-bin保持・描画時集約 |
| [issue-20261122-ba42c9](../../../management/issues/issue-20261122-ba42c9.md) | 未着手 | 0.6 | — | コード | RFD | 321_agent_core, 314_tensor | 学習基盤 | 機能改善 | — | 残件有り | RND の観測の加工（byte を float に直す、自前の統計で正規化する）が、Q の側の Forwarder の並びと別に書かれている |

着手できる 32 / 待ち 0 / 保留 0 / 次版 0 / 解決 0
<!-- issues:end -->
