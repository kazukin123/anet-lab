---
id: issue-20261225-dcae6d
title: "V と A を Body から直接受け取る Dueling Head を BF16 の学習で使うと、最終の V と A が有効 8 ビットに丸められたまま Q になる"
status: 未着手
raised: 2026-12-25
phase: 監査
scope: Dueling Head の直接合成（DirectDuelingHead）と、完成値を出す Body の最終 Linear の精度
kind: コード
area:
  - 324_dqn
  - 315_nn
type: 不具合
domain: アルゴリズム
ai_judge: 残件有り
ai_judged: 2026-12-27
docs:
  - docs/memo/0234_dueling_body_outputs_10rfd.md
  - docs/memo/done/0084_noisynet_10rfd.md
  - docs/design/200_dqn_agents.jp.md
  - docs/design/130_neural_networks.jp.md
rfd:
priority: 中
depends: []
parent:
value: 3
urgency: 2
risk: 2
size: 3
wsjf: 2.3
resolved:
resolution:
memo:
tags: []
---

## 背景

2026-12-25 の監査（観点 defect、範囲 324_dqn）で見つけた。分類は数値の精度。開発者には質問していない。

[RFD0084](../../memo/done/0084_noisynet_10rfd.md#L254) は「Head は最終射影を含めて保護し、低精度で射影した出力を後から FP32 へ cast するだけの実装にしない」と決めている。トピック別まとめの[変えるときの条件](../../wiki/concepts/framework/324_dqn.md#変えるときの条件)も、Head の FP32 の保護を維持することを挙げる。

2026-12-20 の [RFD0234](../../memo/0234_dueling_body_outputs_10rfd.md)（[issue-20261220-6925e7](issue-20261220-6925e7.md)）で、Body が計算し終えた V と A（`dueling_value` と `dueling_advantage`）を Head が直接合成できるようになった。この形では最終の射影が Body の側にあり、上の保護の外に出る。

ホットスポット補正はしていない（`dqn_heads.cpp` の 90 日の変更回数は 3 で、上位に入らない）。

## 事象

次の構成で起きる。

- `learner.quantile_mode` が `none` か `qr`、`head.use_dueling=true`
- `net.body` の `output.[dueling_value]` と `output.[dueling_advantage]` を指定し、その最後の block が `Linear`（`force_fp32` は既定の `false`）
- `DefaultDQNAgent` の設定チェーンに [`@bf16`](../../../apps/runner/config/agent.txt#L164)（Learner だけを BF16 にする）を入れる

道筋は次のとおり。

- Learner は current と目標値の forward を BF16 の autocast の中で行う（[dqn_learner.cpp 3076 行](../../../src/algo/dqn/src/dqn_learner.cpp#L3076)）。
- Network は Body をその autocast のまま計算し、Head の直前で autocast を切って、入力を FP32 に変換する（[nn_impl.cpp 2088 行](../../../src/core/base/src/nn_impl.cpp#L2088)から）。
- Body の `Linear` は、`force_fp32` が `true` のときだけ autocast を切る（[nn_modules.cpp 655 行](../../../src/core/base/src/nn_modules.cpp#L655)、[既定は 596 行](../../../src/core/base/src/nn_modules.cpp#L596)）。したがって V と A を出す最後の `Linear` は BF16 で値を返す。
- 直接合成の Head は射影を持たず、`v + (a - a.mean(1, true))` だけを計算する（[dqn_heads.cpp 57 行](../../../src/algo/dqn/src/dqn_heads.cpp#L57)）。FP32 に変換した時点で、V と A はすでに丸められている。

特徴を受け取る従来の Dueling Head は、最後の射影ごと FP32 で計算するので、同じ `@bf16` でも起きない。

丸めの大きさ: BF16 の有効桁は 8 ビットなので、8 以上 16 未満の値の刻みは 0.0625、誤差は最大 0.031 である。[Atari の基準の実験記録](../../experiments/default-dqn/atari/2026-08-17_baseline.md)では、γ=0.997 の Run の `q_max` が 11.9 だった。V が 12 のとき、1 step の割引による差（1−γ）V は 0.036 で、刻みより小さい。

Actor と評価は `@bf16` でも FP32 なので、同じ重みでも Learner が見る Q と違う値になる。方策変化の診断も FP32 で測る（[788 行](../../../src/algo/dqn/src/dqn_learner.cpp#L788)）ので、この丸めは指標に出ない。

RFD0234 は、Body の出力が元の型で残ること（P8・A10）と Head の合成を FP32 で行うことを決めているが、最後の射影が低精度になることには触れていない。[設計 200 の設定例](../../design/200_dqn_agents.jp.md#body-で-v-と-a-を計算する場合)と設計 130 にも `force_fp32` の注意が無い。テストは、BF16 の V・A を FP32 に変換して合成した値と一致することを確かめるだけで（[dqn_network_integration_test.cpp 143 行](../../../src/algo/dqn/src/dqn_network_integration_test.cpp#L143)から）、FP32 で計算した Q との差は見ない。

コードを読んで確かめた。Run やテストで動かした確認はしていない。

## 影響

- 設計 200 の例のとおりに Body で V と A を作り、`@bf16` で学習すると、丸めの誤差が current の Q と目標値の両方に入り、TD 誤差と PER の優先度に乗る。エラーも警告も出ない。
- 従来の Dueling Head と直接合成を同じ `@bf16` で比べると、構造の差に最終の射影の精度の差が混ざる。
- A は値が小さく丸めも細かいので、行動の順位への影響は V の誤差より小さい見込みである。成績がどれだけ変わるかは測っていない。
- 完成値の出力を使う配布設定と bat は、2026-12-25 の時点でまだ無い。IQN は直接合成を使わないので当たらない。

## 対応方針

- 完成値を出す最後の `Linear` に `force_fp32=true` を付ける決まりにし、設計 200 の設定例と設計 130 の説明に書く。`force_fp32` は既にあるキーで、新しい設定は要らない。
- 付け忘れを黙って通さない。autocast が有効な forward で完成値が FP32 でないとき、Head に FP32 へ変換して渡す前の所で見つけて知らせる。止めるか WARN にするか、置き場（Network の実行か、Learner の最初の更新か）は着手のときに決める。止める形にするなら、BF16 の完成値を受け入れる RFD0234 の A10 とそのテストを改める。
- テスト: 8 以上の V を出す重みで、BF16 の autocast の中の Q が FP32 の Q と許容差の中で一致することを、通常と QR で確かめる。`force_fp32=false` で落ち、`true` で通ることも見る。
- Head の精度を切り替えるフラグは足さない。[不採用の形](../../wiki/concepts/framework/315_nn.md#L115)（RFD0033）に当たる。
- 学習の更新ごとに通る経路なので、完成値を使わない既存の構成の計算と乱数の消費は変えない。同じ seed の再現性と更新 1 回の実時間を前後で比べる。
- AMP の設定の集約は [issue-20261103-f993bc](issue-20261103-f993bc.md) が扱う。この直しは待たずにできる。

## 対応内容
