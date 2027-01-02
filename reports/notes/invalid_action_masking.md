# 作業ノート: 価値ベースの学習で合法でない行動を外す事例

行動の一部が局面ごとに合法でない環境で、DQN 系の公開実装が、Greedy の選択・ε のランダム・学習の目標のどこで、どう行動のマスクを当てるかの事例。DQN が観測の `action_mask` を使っていない課題（issue-20261212-eb08e5）のグリルで、マスクのかけ方と、合法な行動が 1 つも無い局面・終端の局面の mask の扱いを比べるために調べた。

## 1. Tianshou は、Greedy・ε・目標の 3 か所で、観測の `mask` を当てる

- 確かめた日: 2026-12-12
- 確かめた手段: GitHub の原文（master の `tianshou/algorithm/modelfree/dqn.py`・`c51.py`・`qrdqn.py`・`iqn.py` と、v1.1.0 の `tianshou/policy/modelfree/dqn.py`）を web 取得で読んだ。取得した本文は行番号を持たないので、関数名で示す。
- 分かったこと:
  - マスクは観測の中の `mask` で持ち、0 でない値を合法とする。
  - Greedy: master の `compute_q_value` は、合法でない行動の Q を dtype の最小値（float なら `torch.finfo(dtype).min`）で埋めてから argmax する。v1.1.0 の `compute_q_value` は、`min(Q) - max(Q) - 1` を合法でない行動の Q に足す形だった。どちらも −∞ は使わない。
  - ε のランダム: 一様乱数のスコアを行動ごとに作り、合法でない行動を外してから argmax する。合法な行動の中で一様に引く形である。master は、合法な行動が 1 つも無いときは、Greedy の行動を変えない。
  - 学習の目標: 次の局面の観測（`obs_next`）にある `mask` を使い、次の局面の行動を、Greedy と同じマスク付きの選択で選ぶ。Double DQN は online で選び、target で評価する。DQN・C51・QR-DQN・IQN で同じ入口を通る。
  - 合法な行動が 1 つも無い局面: master は、目標の計算でだけ、次の局面の値を 0 にする（`masked_fill_(~has_action, 0.0)`）。行動選択の側には検査が無い。v1.1.0 には、どちらの側にも検査が無い。
  - 分布型: C51 は support との期待値、QR-DQN は分位の平均を作ってからマスクを当てる。IQN は方策の選択を通るので、マスクが効く。
- 出典:
  - Tianshou master `DiscreteQLearningPolicy.compute_q_value`・`add_exploration_noise`・`_greedy_target_q`. https://github.com/thu-ml/tianshou/blob/master/tianshou/algorithm/modelfree/dqn.py
  - Tianshou master `qrdqn.py`・`c51.py`・`iqn.py`. https://github.com/thu-ml/tianshou/tree/master/tianshou/algorithm/modelfree
  - Tianshou v1.1.0 `DQNPolicy.compute_q_value`・`exploration_noise`・`_target_q`. https://github.com/thu-ml/tianshou/blob/v1.1.0/tianshou/policy/modelfree/dqn.py

## 2. TorchRL は、Q の選択と ε のモジュールに、マスクのキーを渡す

- 確かめた日: 2026-12-12
- 確かめた手段: GitHub の原文（main の `torchrl/modules/tensordict_module/exploration.py`・`torchrl/objectives/dqn.py` は全文、`torchrl/modules/tensordict_module/actors.py` は先頭の約 4 万字だけ原文で、残りは取得の道具の要約）を web 取得で読んだ。
- 分かったこと:
  - ε のモジュール（`EGreedyModule`）は、`action_mask_key` を受け取ると、行動の spec のマスクを更新してから spec の乱数で行動を引く。合法な中から引く作りと読めるが、spec の側（`update_mask`）は読んでいない。
  - DQN の損失（`DQNLoss`）は、マスクを自分では当てない。価値の Network の入力のキーを `next` の下にも複製して次の局面を評価するので、Q の選択のモジュールがマスクのキーを入力に持てば、次の局面のマスクも効く、と読める（コードからの推論で、確かめていない）。
  - Q の選択のモジュール（`QValueModule`）は、`action_mask_key` を受け取ると、行動の値を `torch.where(mask, 値, finfo(dtype).min)` で置き換えてから、行動を選ぶ関数に渡す（2 回目の取得で原文を読んだ）。合法な行動が 1 つも無い行を調べる処理は、読んだ範囲には無い。行動を選ぶ関数の本文は読めていない。キーを指定したのに観測に無ければ `KeyError` で止まる。
- 出典:
  - TorchRL `EGreedyModule.forward`. https://github.com/pytorch/rl/blob/main/torchrl/modules/tensordict_module/exploration.py
  - TorchRL `DQNLoss`. https://github.com/pytorch/rl/blob/main/torchrl/objectives/dqn.py
  - TorchRL `QValueModule.__init__`・`forward`. https://github.com/pytorch/rl/blob/main/torchrl/modules/tensordict_module/actors.py
  - 環境の側の `ActionMask` Transform: [TorchRL のサーベイ](../survey/torchrl_survey_2026-11-20.md)（§3.6）

## 3. Stable-Baselines3 contrib は、マスク付きの DQN を持たず、MaskablePPO は全部が合法でない行を調べない

- 確かめた日: 2026-12-12
- 確かめた手段: README の原文と、MaskablePPO の分布（`sb3_contrib/common/maskable/distributions.py`）の原文を web 取得で読んだ。
- 分かったこと:
  - README が挙げるアルゴリズムは ARS、QR-DQN、MaskablePPO、RecurrentPPO、TQC、TRPO、CrossQ で、マスクを扱うのは MaskablePPO だけと読める。
  - `MaskableCategorical.apply_masking` は、合法でない行動の logits を −1e8 の定数に置き換える（−∞ でも dtype の最小値でもない）。エントロピーは、合法でない行動の項を 0 にして足す。
  - 全部の行動が合法でない行を調べる処理も、止める処理も無い。全部が −1e8 になれば、全行動で一様の分布になる（コードから読んだ推論で、原文には書かれていない）。
- 出典:
  - Stable-Baselines3 contrib README. https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/master/README.md
  - `MaskableCategorical.apply_masking`・`entropy`. https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/master/sb3_contrib/common/maskable/distributions.py

## 4. OpenSpiel の DQN は、目標で最小値を当ててから max を取り、終端では値を掛けて消す

- 確かめた日: 2026-12-12
- 確かめた手段: GitHub の原文（master の `open_spiel/python/pytorch/dqn.py`・`open_spiel/python/jax/dqn.py`・`open_spiel/python/rl_environment.py`）を web 取得で読んだ。TF 版の `open_spiel/python/algorithms/dqn.py` は 404 で、親のディレクトリにも無かった。
- 分かったこと:
  - 合法でない行動を埋める値は `finfo(float32).min`（−∞ ではない）。
  - 経験を貯めるとき、その時点の合法な行動の一覧から mask を作る。終端の時点も同じ作り方で、特別な扱いは無い。終端で合法な行動の一覧が空かどうかは、ゲームの側（C++）しだいで、読んでいない。
  - 学習の目標: 次の局面の target の Q を最小値で埋めてから max を取り、「終端でない」の印と割引率を掛けて報酬に足す。終端では次の局面の値が消える。終端でない行で全部が合法でなければ、max は最小値になる。それを防ぐ処理は無い（コードから読んだ推論）。
  - 行動選択: 終端の時点では行動を選ばない（`select_action` が `time_step.last()` で分ける）。ε は合法な行動の中から一様に選び、Greedy は合法な行動の中の argmax を取る。合法な行動が 1 つも無いときを調べる処理は無い。JAX 版の ε の確率は、合法な行動の数で割る形で、0 で割るのを防ぐ処理は無い。
- 出典:
  - OpenSpiel `DQN.add_transition`・`learn`・`_act_epsilon_greedy`・`select_action`・`step`（PyTorch 版）. https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/pytorch/dqn.py
  - OpenSpiel `_loss_fn`・`_act_epsilon_greedy`（JAX 版）. https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/jax/dqn.py
  - OpenSpiel `Environment.get_time_step`. https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/rl_environment.py

## 5. Pgx は、終端の局面の mask を全部合法にする

- 確かめた日: 2026-12-12
- 確かめた手段: GitHub の原文（main の `pgx/core.py` と README）を web 取得で読んだ。API の文書は別のホストへ転送されたので読んでいない。
- 分かったこと:
  - `Env.step` は、`terminated` の局面で `legal_action_mask` を全部 True に置き換える。コメントは、行動の確率を正規化するときに 0 で割るのを避けるため、と理由を書いている。終端の局面ではどの行動も状態を変えない、ともある。
  - 条件は `terminated` だけで、打ち切り（`truncated`）は含まない。
  - 合法でない行動を取ると、その場で終端になる（その局面の mask も全部 True になる）。
- 出典: Pgx `Env.step`・`State`. https://github.com/sotetsuk/pgx/blob/main/pgx/core.py

## 6. PettingZoo の classic は、手番でない agent の mask を全部 0 にする

- 確かめた日: 2026-12-12
- 確かめた手段: GitHub の原文（main の `pettingzoo/classic/connect_four/connect_four.py`・`chess/chess.py`）を web 取得で読んだ。AEC API の文書は取得の道具の要約で読んだ。
- 分かったこと:
  - `observe` は、手番の agent には合法な手から mask を作り、手番でない agent には全部 0 を返す。docstring も同じことを書く。dtype は int8 の 0/1。
  - 終端の手のあとの手番は、最後に指さなかった agent に移る。`observe` は終端を調べないので、その agent には最後の局面の合法な手が出る。最後に指した agent には全部 0 が出る（コードから読んだ推論）。
  - AEC API の文書（要約で読んだ）は、行動のマスクは任意で Env しだいとし、終端での mask の中身は定めていない。例のループは、終端か打ち切りなら mask を読まずに行動を None にする。
- 出典:
  - PettingZoo `ConnectFourEnv.observe`・`step`. https://github.com/Farama-Foundation/PettingZoo/blob/main/pettingzoo/classic/connect_four/connect_four.py
  - PettingZoo `raw_env.observe`・`step`（chess）. https://github.com/Farama-Foundation/PettingZoo/blob/main/pettingzoo/classic/chess/chess.py
  - PettingZoo AEC API（要約で読んだ）. https://pettingzoo.farama.org/api/aec/

## 7. 確かめていないもの

- 確かめた日: 2026-12-12
- 確かめた手段: なし（取得できなかった）。
- 分かったこと: RLlib の行動のマスクの例は、`rllib/examples/rl_modules/classes/action_masking_rlm.py`、`rllib/examples/rl_modules/action_masking_rl_module.py`、親のディレクトリの一覧（`rllib/examples`・`rllib/examples/rl_modules` とその下の `classes`）のどれも 404 で読めていない。DQN に使えるか、最小値の置き方は分からない。
- 出典: なし
