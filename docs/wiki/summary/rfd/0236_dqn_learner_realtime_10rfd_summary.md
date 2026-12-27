---
title: DQN の観測転送・行対応表と Learner ごとの経験作成
page_kind: サマリ
material: "[[docs/memo/0236_dqn_learner_realtime_10rfd.md|0236_dqn_learner_realtime_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-28
---
# DQN の観測転送・行対応表と Learner ごとの経験作成

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0236　DQN の観測転送・行対応表と Learner ごとの経験作成](../../../memo/0236_dqn_learner_realtime_10rfd.md) blob:2eb767cceaa53756456f4ab2695798adcc1b0ba5

## 要点

- DQN の評価用推論と Munchausen のターゲット評価を優先する。子ごとの経験作成は独立して扱う。
- 評価に使うキーを選んだ後、CPU と転送先 CUDA だけで構成される入力のうち、CPU の値を同じストリームで非同期転送する。
- 関数内で転送完了をまとめて待ち、呼び出し側が戻った直後から CPU 入力を再利用できるようにする。
- Munchausen 有効かつ target 方式では、使用前に置き換わる TempoRL の中間表を作らない。
- 最終表は転送先、元の行数、反復が一致すれば再利用する。学習と Replay 診断で各 1 枚まで保持する。
- 子の Learner が明示的に経験不要と答えたときだけ、その子向けの経験作成と更新を省ける。既定は必要とする。
- 実装時には機能の同等性を確かめる。専用の性能測定や改善率の達成は求めない。

## 内容

### 評価用推論の入力（§3.1、§5.1）

同じ CUDA ストリームで後続処理を順に実行しても、CPU はページ固定した入力を書き換えられる。そこで転送末尾を記録し、通常復帰でも途中の失敗でも、開始した転送が入力を使い終えたことを確認する。出力を CPU で読む側の同期は別に必要である。転送不要な経路に待ちを加えず、共通の転送の既定値を維持する。

### 同じ遷移に属する行（§3.2、§5.2）

現在と次の観測は元の行を 2 回、TempoRL の学習では窓終端も含めて 3 回繰り返す。窓終端を使わない診断は 2 回である。検査済みの行対応だけを共有し、評価値やノイズは毎回従来どおり求める。ノイズの共有は同じ評価内で行対応表が結ぶ行に限る。PER で学習バッチ自体も診断すると、直前の群の評価と行数が違えば診断用の表だけを作り直す。行番号を受ける汎用の検査は維持する。

### 経験を配る前の問い合わせ（§3.3、§5.3、§9）

学習停止中にも評価に必要な結果を返す場合や、経験を蓄積して更新結果が空になる場合がある。複数の子を束ねる側は全 lane 分をまとめて配るたびに、子専用の抽出・コピー・転送の前に各子について 1 回だけ `NeedsExperience()` を呼ぶ。統計やスケジュールなどの副作用が必要なら true を返す。親の通知や他の子に必要な経験は保つ。本体への共通の振り分け処理の追加は含めず、公開契約とテストで使い方を示す。

## 主要な概念

- [DQN](../../concepts/framework/324_dqn.md)
- [テンソル処理](../../concepts/framework/314_tensor.md)
- [ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [Agent 共通基盤](../../concepts/framework/321_agent_core.md)
