# 作業ノート: 状態価値を行動価値と別に学ぶとき、どの Network に置くかの事例

状態価値 V を行動価値 Q と別に学ぶ手法が、V を Q と同じ Network に置くか、別の Network に置くかの、公開実装の事例。Q から独立して割引収益を学ぶ Value Head（issue-20261226-51b760）のグリルのために調べた。外的と内的の価値を分ける位置の事例は、[サーベイ](../survey/value_decomposition_head_nstep_survey_2026-11-27.md)の §2 にある。

## 1. IQL（Implicit Q-Learning）の著者の実装は、V を Q と別の Network・別の optimizer で学ぶ

- 確かめた日: 2026-12-26
- 確かめた手段: 公開実装の `learner.py`・`value_net.py`・`critic.py`（master）と、論文の抄録を web 取得で読んだ。ほかのファイルと論文の本文は読んでいない。
- 分かったこと:
  - V（`ValueCritic`）は観測だけを、Q（`DoubleCritic`）は観測と行動を入力に取る。それぞれを別に作り、重みは共有しない。
  - optimizer は V と Q で別々の Adam である。
  - target の複製は Q だけが持ち、V は持たない。Q の目標には、更新した直後の V を使う。
  - V の教師は実際の収益ではない。target の 2 つの Q の小さいほうへ、非対称な二乗誤差（expectile 回帰）で合わせる。
  - 読んだ 3 ファイルには、V と Q で特徴の抽出を共有する箇所は無い。画像の入力を扱う CNN も、この 3 ファイルには無い。
- 出典: Kostrikov, Nair, Levine「Offline Reinforcement Learning with Implicit Q-Learning」（2021-10）。https://arxiv.org/abs/2110.06169 。著者の公開実装 https://github.com/ikostrikov/implicit_q_learning の `learner.py`・`value_net.py`・`critic.py`
