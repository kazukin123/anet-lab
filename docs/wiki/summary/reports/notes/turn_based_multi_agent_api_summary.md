---
title: "作業ノート: 交代で行動する複数 agent の Env の口の事例"
page_kind: サマリ
material: "[[reports/notes/turn_based_multi_agent_api.md|turn_based_multi_agent_api]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-16
---
# 作業ノート: 交代で行動する複数 agent の Env の口の事例

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[作業ノート: 交代で行動する複数 agent の Env の口の事例](../../../../../reports/notes/turn_based_multi_agent_api.md) blob:d574c745a2b22a8075602c9892e79265a3d2c22e

## 要点

- PettingZoo の論文は、全員が同時に行動する形でターン制のゲームを扱うと、行動しない agent にダミーの行動を渡し続けることになると書き、1 人ずつ順に行動する形を提案する。
- RLlib は、観測の辞書に次に行動する agent の分だけを入れる。行動していない agent の報酬も、同じ step の辞書で返せる。
- EnvPool の非同期の形は、step を終えた Env の分だけを、Env の番号を添えて返す。
- OpenSpiel の PyTorch 版の DQN は、agent 自身が直前に行動した時点を覚え、次に呼ばれた時点とつないで遷移を積む。
- Tianshou の MultiAgentPolicyManager は、行を agent の番号で分けてそれぞれの方策に渡し、ダミーの観測を作らない。
- 2026-12-13 に、課題 edb222 の起票と RFD0225 のグリルのために調べた。

## 内容

### 行動しない agent をどう渡すか

ライブラリは、全員分を渡してダミーを入れる形と、行動する分だけを抜き出して渡す形に分かれる。PettingZoo は、並列に更新する形では全員が行動できない場面で no-op の行動が要ることも挙げる。EnvPool と Tianshou は番号を添えて一部の行を渡す。RLlib は辞書の鍵の有無で表し、終局の step では全員の観測を返す。

### 遷移をだれが作るか

OpenSpiel の DQN では、自分の手番のときだけ行動を選び、次の呼び出しで遷移を 1 件積む。報酬は次に渡された時点の自分の分 1 つで、相手の手番のあいだの報酬を足し合わせる処理は無い。終局でも、覚えた行動があれば終局の印を付けて積む。

### 確かめていないこと

行動していない agent に届いた報酬を次の手番まで足し合わせるかは、RLlib の文書に書かれていない。OpenSpiel で agent の呼び出しをどう繰り返すかも、読んだファイルには無い。

## 主要な概念

- [318 強化学習 共通基盤](../../../concepts/framework/318_rl_core.md)
- [321 Agent 共通基盤](../../../concepts/framework/321_agent_core.md)
