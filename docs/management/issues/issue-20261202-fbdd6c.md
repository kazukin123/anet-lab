---
id: issue-20261202-fbdd6c
title: 設計 135 に、選んでいない部品の定義を黙って無視すること、running の既定値、obs_norm の診断値、PPO と上位エピソード記憶の場合が書かれておらず、ADR 0026 の注記も ADR 0095 に追いついていない
status: 解決
raised: 2026-12-02
phase: 監査
scope: docs/design/135_forwarder_and_perception.jp.md（日英）と ADR 0026 の注記
kind: 文書
area:
  - 314_tensor
  - 324_dqn
type: 不整合
domain: 学習基盤
ai_judge: 残件無し
ai_judged: 2026-12-13
docs:
  - docs/design/135_forwarder_and_perception.jp.md
  - docs/adr/0026-atari-env-single-seam-own-preprocessing.md
  - docs/adr/0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md
rfd: "[[0224_design_doc_drift_fixes_10rfd]]"
priority: 中
depends: []
parent:
value: 3
urgency: 3
risk: 2
size: 2
wsjf: 4
resolved: 2026-12-13
resolution: 対応済み
memo:
tags: []
---

## 背景

2026-12-02 の監査（drift × `docs/design/135_forwarder_and_perception.jp.md`）で見つけた。開発者には質問していない。135 の本筋（型・関数・処理の順・既定値・照合・エラー）と、コードが読む `DefaultDQNAgent.` 以下の 30 キーは、コードと一致している。ずれは書かれていないことと、ADR 0026 の古い注記に集まる。直すのは文書だけと見立てた。

## 事象

- §7.3（316 行）は「選んだ部品の未読キーを拒む」とだけ書く。`structure` に無い部品の定義は `ReadNamedBlocks` が在庫として扱い、エラーも WARN も出さない。テストも無視することを確かめている。[forwarder.cpp 240行](../../../src/core/base/src/forwarder.cpp#L240)
- §7.1（290〜292 行）は `running` のキー名だけを並べる。既定は `use_clipping=true`、`clip_range=10`、`use_centering=false`、`epsilon=1`、`use_robust_update=true`、`robust_warmup_count=200`、`robust_std_threshold=5`、`post_process_type=1`（SymLog）、`post_process_threshold=10` で、`post_process_type` の 0〜3 の意味も書かれていない。[forwarder.cpp 143行](../../../src/core/base/src/forwarder.cpp#L143)
- `obs_norm.*` の診断値（scalar の `count`・`mean_mean`・`std_mean`・`clip_ratio`・`robust_outlier_ratio`、tensor の `mean`・`std`）は、135 の §6.3（218 行）が `clip_ratio` に触れるだけで、どの設計文書にもキーと意味が無い。`ForwarderBuilder::GetScalar` は最初に値を返した部品の値だけを使う。`metrics_scalar.txt` の `@full` が 5 つを購読している。[forwarder.cpp 490行](../../../src/core/base/src/forwarder.cpp#L490)・[scaler.hpp 25行](../../../src/core/base/include/anet/scaler.hpp#L25)
- §6.5（251・261 行）の図は `HeatMapPanel` が可視化の関数を呼ぶと書く。`SweepHeatMapPanel::CreateObserver` は関数を取って Observer に渡すだけで、呼ぶのは通知元のスレッドで動く `SweepedHeatMapObserver::Render` である。[observers.cpp 497行](../../../src/core/base/src/observers.cpp#L497)
- §6.5（262 行）と §7.2（308 行）が「単フレーム」と書く。CONTEXT.md の Frame の項は「フレーム」を避ける語にしている。
- §1.3（22 行）は Builder を使わない Agent を Rainbow・MuZero・ImageCls だけ挙げる。PPO も Builder を使わず、長さ 1 の stack 軸を自分で足す。[ppo_network_model.cpp 86行](../../../src/algo/ppo/src/ppo_network_model.cpp#L86)
- §3（70 行）は `CompletedPerception` を「DefaultDQN 側」と書き、§4 のコードマップに置き場所が無い。実体は `dqn_learner.cpp` の 67〜136 行と `dqn_config.hpp` の 222〜240 行にある。
- §6.4（245 行）と §7.2（304 行）は、Learner の ReplayBuffer を 1 個として読める。`top_episode.enabled` のとき Learner は Mixed と EpisodeCapturing の ReplayBuffer を組み、spec は `ReplayDelegate` が primary から返す。[dqn_learner.cpp 1121行](../../../src/algo/dqn/src/dqn_learner.cpp#L1121)
- §6.1（168 行）は、`learner.enabled=false` だと Sample 用の Forwarder を作らず照合もしないことを書かない。[dqn_learner.cpp 1069行](../../../src/algo/dqn/src/dqn_learner.cpp#L1069)
- §8（332〜337 行）のテストの表に、`stacker_test.cpp`、`scaler_test.cpp`、Env の `[forwarder]` タグのテストが無い。
- ADR 0026 の 3 行目（2026-11-23 の注記）は「Actor と Replay の frame stack は Perception の FrameStack の定義を使う」と書く。ADR 0095 で枚数とキーは Agent 全体の `frame_stack.*` へ移り、`FrameStackFactory` は `type` 以外を読まない。注記は 0095 を指さない。リンク切れの部分は [issue-20261123-98baff](issue-20261123-98baff.md) が持つ。[0026](../../../docs/adr/0026-atari-env-single-seam-own-preprocessing.md#L3)

## 影響

- Run のプロファイルで `perception.structure ?= stack` に変え、`perception.block.[norm].mode = running` を残すと、正規化は黙って効かない。135 からはそれが分からない。
- `mode=running` をふつうの標準化と思い込む。実際は平均を引かずに x/std で割り、10σ を超える値を SymLog で縮める。
- `none`・`constant` で `obs_norm.count` が 0 になるのを統計が止まったと誤読し、`Normalize` を 2 つ並べたときに 2 つ目の統計が見えないことに気づけない。
- Atari の枠から ADR 0026 を読んだ人が、枚数を `perception.block.[stack]` の下に書こうとして未読キーで拒まれ、正しい置き場所が分からない。
- stack 軸を足すもう 1 つの仕組み（PPO）に気づかず、ADR 0086 に関わる変更で直し漏れが出る。

## 対応方針

135 を今の実装に合わせて書き足す（en も同じ箇所）。`obs_norm.*` の診断値は 135 か 140 のどちらに置くかを書くときに決める。ADR 0026 には ADR 0095 を指す注記を足す。

## 対応内容

- 2026-12-13 RFD0224: この課題を題材に、開発者の指示で問いを出さずに推奨の既定で RFD を起こした（決定 D8・D9、受入 8・9）。対応方針の「英訳も直す」は改め、英訳は直さない（D12。手で一部だけ直すと翻訳元の記録と食い違うため、翻訳の工程で作り直す）。ADR 0026 の注記は、ADR 0095 を改めた ADR 0107 を指す形にした（D9）。確かめ: RFD のレビュー（Claude と Codex）を 3 往復で受け、両方 OK。[RFD](../../memo/0224_design_doc_drift_fixes_10rfd.md)
- 2026-12-13 RFD0224 実装: 設計135 の在庫、正規化の既定と診断、PPO、状態スイープ、Replay とテストを補足。ADR 0026 に決定の経緯を追記。確かめ: 受入8・9の検索が通り、ADR は注記と空行の追加だけ。[RFD](../../memo/0224_design_doc_drift_fixes_10rfd.md)・[実装記録](../../memo/0224_design_doc_drift_fixes_20impl.md)

## 備考

- 2026-12-13 状態を `未着手` から `調査中` へ変更。工程の出来事による（RFD0224 の起草を始めた。開発者の指示で、問いを出さずに推奨の既定で決めるグリル）。
- 2026-12-13 状態を `調査中` から `対応中` へ変更。工程の出来事による（RFD0224 の実装計画を保存した）。
- 2026-12-13 状態を `対応中` から `解決` へ変更。コミットの準備で解決の候補を選んだ。Forwarder の設定と診断を補い、ADR 0026 から現行の決定を参照できるようにしたため、残件無しと判定した。
