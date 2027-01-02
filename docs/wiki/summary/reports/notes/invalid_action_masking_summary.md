---
title: 合法でない行動を選択と目標から外す方法
page_kind: サマリ
material: "[[reports/notes/invalid_action_masking.md|invalid_action_masking]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
updated: 2026-12-13
---
# 合法でない行動を選択と目標から外す方法

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[合法でない行動を選択と目標から外す方法](../../../../../reports/notes/invalid_action_masking.md) blob:6f8a81b4d8818ccbc6b13e8a9d4aee0f1dc78ffa

## 要点

- Tianshou は Greedy、ε 探索、目標のそれぞれで mask を使う。
- TorchRL は Q の選択と探索を別々に構成する。
- OpenSpiel は終端の目標の寄与を掛け算で消す。
- Pgx では終端の全行動を合法にする。PettingZoo では手番外で全てが 0 になる例がある。
- マスクを使う場所と合法手のない行の扱いは別々に確認する必要がある。

## 内容

### 選択と探索

Tianshou の master は合法でない行動の値を dtype の最小値で置き換えて最大を探す。探索では行動ごとに一様乱数を引き、合法な行動に絞って最大を選ぶ。目標用の次の行動を選ぶときは次の観測の mask を使う。合法手が一つもないときに次の価値を 0 にする処理は目標側にある。Actor の選択で同じ検査を期待することはできない。

TorchRL は選択と探索にそれぞれマスクのキーを渡す。Stable-Baselines3 contrib の MaskablePPO はマスク付き DQN の例にはならず、全てが禁止された行の検査も確かめられない。

### 終端と手番外

OpenSpiel の DQN は最大値を求める前に対象外の行動を除き、終端では次の値の寄与を消す。Pgx の終端の表現と、PettingZoo の classic で手番のない agent に返す表現は用途が異なる。全て 0 という値だけから終端と決められない。

### 確認の限界

公開実装の読解であり、全ての版や利用者側の環境が同じ入力を返すことまでは示していない。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../../concepts/framework/324_dqn.md)
- [321 Agent 共通基盤](../../../concepts/framework/321_agent_core.md)
- [320 Env 共通基盤](../../../concepts/framework/320_env_core.md)
