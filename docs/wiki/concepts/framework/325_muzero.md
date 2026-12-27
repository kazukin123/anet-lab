---
title: 325 Agent個別実装 MuZero系列
page_kind: フレームワーク
aliases:
  - 325_muzero
description: MuZeroAgentは登録済みAgentの試作実装である。
updated: 2026-12-17
---
# 325 Agent個別実装 MuZero系列

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [フレームワーク](../../index.md#フレームワーク)

## 概要・責務

- MuZeroAgentは登録済みAgentの試作実装である。（出典: [Agentと学習](../../../design/110_agents_and_learning.jp.md)、§2.4）。
- MuZeroAgentも、Runnerが系統の公開初期化関数を呼んで登録し、同じ関数を何度呼んでも登録は1回である（出典: [Agentと学習](../../../design/110_agents_and_learning.jp.md)、§2.4）。
- MuZeroAgent の Actor と Learner は、無効な行（`BatchState::active` が偽）を受け取ると入口で止まり、最初の lane を報告する（出典: [Agentと学習](../../../design/110_agents_and_learning.jp.md)、§2.1「有効な行」）。

## 成立の経緯

- 2026-07-20: batch Envの仕様とAgent生成の接続を更新した（出典: [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md)、題・目的）。
- 2026-08-30: Network Head構築のweight norm設定を接続した（出典: [RFD0065](../../../memo/done/0065_nn_spectral_norm_10rfd.md)、題・目的）。
- 2026-09-08: Actor 設定は名前付きカタログ参照とし、Agent インタフェースから RunMode を外す（出典: [ADR 0038](../../../adr/0038-actor-config-catalog-without-runmode.md)、本文）。
- 2026-09-19: MuZero試作AgentのActor生成をカタログ参照へ移行した（出典: [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md)、題・目的）。
- 2026-10-10: 共通 Network に NoisyNet の実行設定を導入した際、MuZero の推論を既定の forward 経路へそろえた（出典: [RFD0084](../../../memo/done/0084_noisynet_10rfd.md)、§4.2）
- 2026-10-26: ProfiledValueの導入対象を本線の探索・学習へ絞り、試作MuZero固有の温度は対象外とした（出典: [RFD0101](../../../memo/done/0101_exploration_schedule_profiled_value_10rfd.md)、§3の非ゴール）。
- 2026-11-11: MuZeroのReplayのエピソード終端での価値ターゲットの打ち切りとunroll窓のmaskに、短いエピソードを手で作る5場面のテストを足した（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§1.1・§4 D4）。
- 2026-11-12: MuZeroのActorのカタログ項目を読み口の範囲で読み、読まれない設定キーがあれば構築時に止めるようにした（出典: [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md)、§4 D3）。
- 2026-11-17: MuZeroのActorは、nn_traceを求める呼び出しを受けても何も入れず、最初の1回だけWARNを出すようにした（出典: [RFD0170](../../../memo/0170_nn_trace_capture_unification_10rfd.md)、§4 D12・§6.4）。
- 2026-11-19: MuZero系を基盤の外の系統のライブラリへ出し、登録をライブラリの初期化関数（`InitMuZero`）に移した（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.1 D4・D7・D8）。
- 2026-11-20: `InitMuZero`も、何度呼んでも登録を1回だけ行うようにした（出典: [RFD0192](../../../memo/0192_concurrency_and_boundary_defect_fixes_10rfd.md)、§5 D11・§6.5）。
- 2026-11-21: MuZeroの試作Agentの設定の誤りの文面（隠れ状態の次元、温度の予定のstart・end）が、設定キーを完全キーで示すようにした（出典: [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md)、§8.3）。
- 2026-11-23: 文書の呼び名をRFDへ改めるのに合わせて、MuZeroのテストのファイル名の番号の形も改めた（出典: [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md)、§5.2・§9.6）。
- 2026-11-23: MuZeroのActorも、強制行動を`MakeActionOptions`の欄で受け、行動の差し替えだけを行い、探索木と行動の情報は探索の結果のままにした（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.2 D12・D14）。
- 2026-12-02: MuZero試作の監査の課題5件を直した。展開数と探索回数を構築時に1以上か検査し、低温で訪問回数の重みが溢れる場面だけ最大訪問回数で割って作り直し、学習の診断値4つを有効な標本を持つ時点の数で割り、探索の逆伝播を手計算と突き合わせるテストを足した（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、題・§1.1・§1.4）。
- 2026-12-13: Actor の `MakeAction` と Learner の `UpdateFromBatch` の入口に、全行が有効かの検査を足した（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§4 D2・§6.3）。

## 選ばなかった形

- MuZero固有の温度を今回ProfiledValueへ移す形 — 範囲外: 試作Agentの探索設定で本線のDQNと器が違い、今は本線へ戻す予定が無い。再開条件: MuZeroを本線へ戻すとき（出典: [RFD0101](../../../memo/done/0101_exploration_schedule_profiled_value_10rfd.md)、§3の非ゴール）。
- MuZeroのReplayのテストで見つかった食い違い（打ち切りの式など）を、テストを足すRFD0122の中で直す形 — 範囲外: 振る舞いを変えると、今の振る舞いをテストで固めるゴールに反し、直し方の判断が要る。見つかったら起票の候補にする（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§3.2・§4 D15）。
- Agent全体を1本のライブラリにする形 — 不採用: MuZeroやImageClsがDQNの部品を読むことを、機械が止めない（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§4.3）。
- MuZeroをTrainで強制する形 — 範囲外: 人の操作をTrainへ届ける別のRFD（RFD0160）で決める（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§6.2 D14・§15）。
- MuZeroの観測の加工をForwarderの並びに載せる形 — 範囲外: deviceへ移すだけで、載せても消える重複が無い（出典: [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md)、§2 のNG7）。
- Actor の生成要求に RunMode を残して行動方策を分岐させる — 不採用: 利用側の用途名から Actor の中身を推定する契約が残り、用途ごとにカタログの定義を選ぶ利点を失う（出典: [ADR 0038](../../../adr/0038-actor-config-catalog-without-runmode.md)、Considered Options）。
- 低温の訪問回数の重みを、いつも最大訪問回数で割ってから累乗する1本の式にする形 — 不採用（既定にしない）: 値は数学的に同じだがfloatの丸めが変わり、出荷設定の温度でも方策ターゲットの末尾の桁と、まれに抽選の境目の行動が変わる（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.3・§4 U3）。
- 学習の診断値の分母を、時点の数K+1に固定する形 — 不採用（退けた形）: 全部maskで落ちた時点が0として平均を下げる（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§4 U4）。
- 学習の診断値を、全時点の有効な標本をまとめた1つの平均にする形 — 不採用（退けた形）: 標本の多い時点ほど重くなり、時点ごとの平均の形から離れる（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§4 U4）。
- 損失の4つのmetrics（`loss.*`）も診断値と同じ分母に変える形 — 不採用: 勾配のスケール1/Kを掛けた学習の目的の値で、課題の対応方針は診断の分母を勾配のスケールと分けるとしている（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.3・§4 U4）。
- 展開数と探索回数のほかの整数の設定キー（`n_step`・`batch_size`・`capacity`など）の範囲検証 — 範囲外: 題材の課題が挙げておらず、0以下で何が起きるかを確かめていない。新しい課題の候補にした（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.3・§4 U8）。
- MuZeroのReplayのtruncatedの補い値をRFD0215で直す形 — 範囲外: 直し方の判断が残る別の課題で、今のテストが今の値を断定している（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.3）。
- NN構造図の8設定の読み取りの写し（`muzero_proto_agent.hpp`の8行を含む）をRFD0215で直す形 — 範囲外: DQN・ImageCls・PPOにもまたがる別の関心である（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.3）。
- MuZero を無効な行に対応させる形 — 範囲外: Agent ごとの学習の作りの別の関心である。再開条件: 束ねる構成の子にする需要が出たとき（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§1.3）。

## 変えるときの条件

一般の条件は[リファクタリング観点](../../../quality/refactor.md)の「ガードレール」、テストの充足は[定点統計](../../../../reports/stats/trend.md)の「テスト充足」を見る。

- MuZeroのReplayの価値ターゲットの打ち切りとunroll窓のmaskは、5場面のテストが今の値のまま断定している。truncatedで終わるときに補う値が、打ち切った次の状態ではなく最後のstep自身の`root_value`であることも、誤りの疑いをテストのコメントに書いたうえで断定している（出典: [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md)、§4 D4・D15）。
- MuZeroのライブラリは基盤の公開ヘッダだけを読み、テストは兄弟のライブラリに依存しない。ターゲットの依存とincludeは、検索と道具の検査で確かめる（出典: [RFD0182](../../../memo/0182_source_layout_10rfd.md)、§5.4・§6 のS3-1〜S3-5）。
- MuZero のように名前付き NN 実行設定を持たない Agent では、既定の forward を使い、Noisy の計算を μ-only とする（出典: [RFD0084](../../../memo/done/0084_noisynet_10rfd.md)、§4.2）
- 訪問回数から方策ターゲットと行動を作る計算は、今の式（訪問回数を1/温度乗）の重みの総和が有限な場面で、方策ターゲットの値・行動・乱数を引く回数と順を変えない。温度が0.001未満の分岐の結果も変えない（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§5.2・§4 U3）。
- 学習の目的（`loss.total`）と勾配、更新後のパラメータ、損失の4つのmetrics、4つの診断の鍵の名前は、診断値の分母を直したときにも変えていない（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§5.2）。
- 前後比較は、GridMazeのMuZeroの短いRunをRunと盤面のseedを1にして流し、性能の系列・4つの診断・基準間で揺れた背景評価の系列だけを除いて、scalarの全点、設定の記録、WARN・ERRORの一致を見る。先に基準の実行体どうしを比べて背景評価の揺れを切り分ける。固定入力のActor・Learnerのテストで、laneごとの行動、勾配と更新後の全パラメータの同一性も確かめる（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§1.5・§4 U9・§7 A7）。
- 実時間は、Releaseで基準と変更後を交互に3巡以上流し、変更後の中央値が基準の最大値以下かで見る（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§7 A8）。
- 探索の逆伝播（根と辺・子の訪問回数と辺のQ）は、出力が定数の小さなNetworkで回した探索の値を手計算と突き合わせるテスト（`[rfd0215][muzero][mcts_backprop]`）が断定している（出典: [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md)、§4 U5・U6）。
- 有効な行のフラグが未定義か全部真なら、入口の検査で止まらない（出典: [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)、§6.3・§8）。

## 外の事例

- 9 路盤で Gumbel MuZero を 1 手 2 回で学習した比較でも、評価は各方式 800 回だった。 → 詳しくは [Gumbel 探索と偶然の分岐](../methods/gumbel_search.md)（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2）
- 2048 の学習モデルで根の候補を 3 手に固定し、学習時 3 回が 16・50 回を上回った例がある。平均 394,645 点を得た評価は 1 手 50 回。 → 詳しくは [Gumbel 探索と偶然の分岐](../methods/gumbel_search.md)（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§3）
- MAPLE の自己対戦は Gumbel AlphaZero の 16 回 × 5 世界。木の共有の効果は世界の引き方とゲームで変わった。 → 詳しくは [不完全情報での探索](../methods/imperfect_information_search.md)（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2）
- 世界別 UCT に対して MO-ISMCTS は LOTR:C で時間とともに優位が広がり、Phantom では 1 手 1.5 秒を超えると相対的に弱くなった。 → 詳しくは [不完全情報での探索](../methods/imperfect_information_search.md)（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2）
- 乱数と秘密のない小盤では、1 手 100 回、1 反復 500 局で探索の値を教師にした方が終局教師より速く学んだ例がある。 → 詳しくは [自己対戦の教師と相手選び](../methods/self_play_learning.md)（出典: [学習と自己対戦](../../../../reports/survey/alphazero_learning_survey_2026-12-16.md)、§2）
- Hex での学習量と評価時の計算の交換は、学習中の探索サイズを 64 に固定した結果。学習時のネットの大きさ・探索量・局数の最適な配分は分からない。 → 詳しくは [自己対戦の教師と相手選び](../methods/self_play_learning.md)（出典: [学習と自己対戦](../../../../reports/survey/alphazero_learning_survey_2026-12-16.md)、§5）
- MiniZero は Gumbel の根と内部の PUCT を組み合わせる。根の候補選択は仮の損失を数えず、候補 16 手、探索 16〜31 回では半減しない。 → 詳しくは [探索の正しさと計算費の測り方](../measurement/search_evaluation.md)（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4）

## 関係

- [共通ReplayBufferとの境界](../../../design/150_replay_buffer.jp.md)、§2.5。
- 設計: [Agentと学習](../../../design/110_agents_and_learning.jp.md)、§2.4。
- ユーザーガイド: [Run実行ガイド](../../../design/020_user_guide_run.jp.md)。
- 含まれるアプリケーション: なし。

## ファイル

点検が作り直す。手で直さない。

- [CMakeLists.txt](../../../../src/algo/muzero/CMakeLists.txt)
- [muzero.hpp](../../../../src/algo/muzero/include/anet/algo/muzero.hpp)
- [muzero.cpp](../../../../src/algo/muzero/src/muzero.cpp)
- [muzero_actor_test.cpp](../../../../src/algo/muzero/src/muzero_actor_test.cpp) / [muzero_actor_test.hpp](../../../../src/algo/muzero/src/muzero_actor_test.hpp)
- [muzero_based_agent.cpp](../../../../src/algo/muzero/src/muzero_based_agent.cpp) / [muzero_based_agent.hpp](../../../../src/algo/muzero/src/muzero_based_agent.hpp) / [muzero_based_agent_test.cpp](../../../../src/algo/muzero/src/muzero_based_agent_test.cpp)
- [muzero_config_baseline_test.cpp](../../../../src/algo/muzero/src/muzero_config_baseline_test.cpp)
- [muzero_fixed_update_test.cpp](../../../../src/algo/muzero/src/muzero_fixed_update_test.cpp)
- [muzero_proto_agent.cpp](../../../../src/algo/muzero/src/muzero_proto_agent.cpp) / [muzero_proto_agent.hpp](../../../../src/algo/muzero/src/muzero_proto_agent.hpp)
- [rfd0101_muzero_test.cpp](../../../../src/algo/muzero/src/rfd0101_muzero_test.cpp)

## RFD の一覧

点検が作り直す。手で直さない。

- [RFD0034](../../../memo/done/0034_imagecls_batch_input_10rfd.md) — ImageCls 専用 batch 入力コンポーネント / BatchEnv adapter
- [RFD0061](../../../memo/done/0061_eval_slot_policy_override_10rfd.md) — PRD 061: Actor 設定カタログと eval スロットごとの方策 / network 指定
- [RFD0065](../../../memo/done/0065_nn_spectral_norm_10rfd.md) — NN Spectral Normalization（weight_norm.mode）PRD
- [RFD0084](../../../memo/done/0084_noisynet_10rfd.md) — NoisyNet (Noisy Networks for Exploration) PRD
- [RFD0101](../../../memo/done/0101_exploration_schedule_profiled_value_10rfd.md) — 探索と学習のパラメータを ProfiledValue で時間変化させる PRD
- [RFD0117](../../../memo/0117_warn_policy_and_unread_config_10rfd.md) — RFD0117: WARN の意味の線引きと、読まれない設定の検出 RFD
- [RFD0122](../../../memo/0122_small_refactor_and_test_gap_fixes_10rfd.md) — RFD0122: 小さなリファクタリングとテストの空白をまとめて片づける
- [RFD0161](../../../memo/0161_observation_pipeline_10rfd.md) — 観測パイプライン（観測加工の定義と spec の一元化）と強制行動の `MakeAction` 入力化 暫定 RFD
- [RFD0170](../../../memo/0170_nn_trace_capture_unification_10rfd.md) — RFD0170: forward の名前付き出力を capture に一本化し、nn_trace を要求した step だけ作る RFD
- [RFD0182](../../../memo/0182_source_layout_10rfd.md) — ソース配置の見直し（置き場の規則、Agent の系統ごとのライブラリ、DQN のファイル分割、テストの参照範囲）RFD
- [RFD0192](../../../memo/0192_concurrency_and_boundary_defect_fixes_10rfd.md) — RFD0192: 監査で見つかった不具合 5 件をまとめて直す（Notifier の同時実行、動画の画像の大きさ、強制行動の device、重複登録、QValuePanel の平滑化）
- [RFD0194](../../../memo/0194_config_key_full_names_in_messages_10rfd.md) — RFD0194: エラー・WARN・INFO が示す設定キーを完全キーにする（device の二重の fatal、指標名、用語の不整合 6 件を含む）
- [RFD0195](../../../memo/0195_document_term_rfd_and_4digit_numbers_10rfd.md) — RFD0195: 文書の呼び名を RFD に改め、番号を 0 埋めの 4 桁にし、今使っている場所をすべて移す PRD
- [RFD0215](../../../memo/0215_muzero_audit_fixes_10rfd.md) — RFD0215: MuZero の設定の範囲検証・低温での溢れ・学習の診断値の分母と、探索のテスト
- [RFD0225](../../../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) — RFD0225: BatchState に行ごとのフラグを足し、DefaultDQN を、手を決めない行の混ざった観測と経験に対応させる

## 課題

issueの道具（`wiki_support.py maps`）が作り直す。手で直さない。

<!-- issues:begin -->
| ID | 状態 | WSJF | 待ち | 対象 | 工程 | 領域 | 分類 | 種類 | RFD | AIの判定 | 課題 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [issue-20261225-f32961](../../../management/issues/issue-20261225-f32961.md) | 未着手 | 4.5 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 残件有り | MuZero の Network の出力が NaN になると、探索が行動 -1 を選んで辺の配列を範囲外参照し、Release の Run が理由を出さずに落ちる |
| [issue-20261201-254e13](../../../management/issues/issue-20261201-254e13.md) | 未着手 | 4.0 | — | コード | 監査 | 315_nn, 324_dqn, 325_muzero, 326_ppo | 学習基盤 | リファクタリング | — | 残件有り | NN 構造図の同じ8設定を4つの Agent がそれぞれ列挙して読む |
| [issue-20261225-5a43be](../../../management/issues/issue-20261225-5a43be.md) | 未着手 | 3.0 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 残件有り | MuZero の Replay と Learner の設定に値域と組み合わせの検査が無く、一度も学習しない Run や勾配の向きが逆の Run が、何も知らせずに最後まで進む |
| [issue-20261225-680942](../../../management/issues/issue-20261225-680942.md) | 未着手 | 3.0 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 残件有り | MuZeroAgent.model.structure.* の 6 キーは読まれるだけで Network に使われず、書き換えても構造が変わらないまま、効いた設定として記録に残る |
| [issue-20261225-09fc48](../../../management/issues/issue-20261225-09fc48.md) | 未着手 | 2.7 | — | コード | 監査 | 316_config, 324_dqn, 325_muzero, 326_ppo | 基盤 | リファクタリング | — | 残件有り | 設定の値域と選択肢の検査を書く共通の関数が core に無く、DQN・PPO・ImageCls・MuZero・正規化の部品が別々に書いている |
| [issue-20261225-df5bc4](../../../management/issues/issue-20261225-df5bc4.md) | 未着手 | 2.5 | — | コード | 監査 | 325_muzero | 学習基盤 | リファクタリング | — | 残件有り | MuZero の割引率が mcts.discount と buffer.gamma の 2 つの設定キーに分かれ、片方だけ変えると探索と学習が違う割引率で進む |
| [issue-20261103-2d66d2](../../../management/issues/issue-20261103-2d66d2.md) | 未着手 | 2.2 | — | コード | RFD | 324_dqn, 321_agent_core, 325_muzero, 315_nn | 学習基盤 | 調査 | [RFD0134](../../../memo/0134_network_lock_audit_10rfd.md) | 残件有り | 999: train/eval mode 整理後の排他精査 RFD（草案） |
| [issue-20261103-5addea](../../../management/issues/issue-20261103-5addea.md) | 未着手 | 2.2 | — | コード | RFD | 311_dev_tools, 318_rl_core, 315_nn, 312_util, 317_metrics, 321_agent_core, 319_gui, 316_config, 322_env_individual, 324_dqn, 110_runner_app, 325_muzero, 313_profiling | 開発 | リファクタリング | [RFD0079](../../../memo/0079_cpp_internal_linkage_convention_10rfd.md) | 残件有り | RFD0079: .cpp の内部リンケージと namespace インデント規約 |
| [issue-20261103-785e68](../../../management/issues/issue-20261103-785e68.md) | 未着手 | 2.0 | — | コード | RFD | 315_nn, 318_rl_core, 321_agent_core, 324_dqn, 319_gui, 320_env_core, 314_tensor, 312_util, 110_runner_app, 322_env_individual, 325_muzero | 開発 | リファクタリング | [RFD0169](../../../memo/0169_outside_core_extension_layout_10rfd.md) | 残件有り | anet-core の外で実装する拡張点とコード配置の規約 |
| [issue-20261110-d21e5f](../../../management/issues/issue-20261110-d21e5f.md) | 未着手 | 1.2 | — | コード | RFD | 318_rl_core, 325_muzero | 学習基盤 | 不具合 | — | 残件有り | MuZeroのReplayで、truncatedで終わるときに補う価値が、打ち切った次の状態ではなく最後のstep自身のroot_valueになっている |
| [issue-20261103-f993bc](../../../management/issues/issue-20261103-f993bc.md) | 未着手 | 0.5 | — | コード | RFD | 321_agent_core, 324_dqn, 325_muzero, 315_nn | 学習基盤 | リファクタリング | [RFD0164](../../../memo/0164_nn_forward_amp_consolidation_10rfd.md) | 残件有り | NN 実行設定への AMP の集約（全 Agent 対象） |

着手できる 11 / 待ち 0 / 保留 0 / 次版 0 / 解決 0
<!-- issues:end -->
