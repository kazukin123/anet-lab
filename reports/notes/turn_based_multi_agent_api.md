# 作業ノート: 交代で行動する複数 agent の Env の口の事例

2 人が交代で打つゲームのように、一度に行動する agent が一部だけの Env を、公開のライブラリがどういう口で渡すかの事例。席ごとに別の Agent を束ねる構成で、手を決めない行を子にどう伝えるかの課題（issue-20261213-edb222）の起票で調べた。

## 1. PettingZoo の論文は、全員が同時に行動する形では、行動しない agent にダミーの行動を渡し続けることになると書く

- 確かめた日: 2026-12-13
- 確かめた手段: ar5iv の HTML 版を web 取得で読んだ。本文の先頭約 4 万字は原文、残りは取得の道具の要約で、下の項目は原文の部分による。
- 分かったこと:
  - 題は「PettingZoo: A Standard API for Multi-Agent Reinforcement Learning」、著者の先頭は J. K. Terry。arXiv の番号は 2009.14471。
  - 2.1 節（Partially Observable Stochastic Games and RLlib）は、全員が同時に行動する形（POSG と、それに沿う RLlib の口）の問題の 1 つ目に、チェスのような厳密なターン制のゲームでは、行動しない agent にダミーの行動を渡し続ける必要があることを挙げる。
  - 5 節（The Agent Environment Cycle Games Model）は、agent が 1 人ずつ順に行動するモデル（AEC games）を提案する。同じ節は、並列に更新する形では、全員が行動できない場面で no-op の行動が要る、とも書く。口の設計は 6 節（API Design）にある。
- 出典: J. K. Terry ほか「PettingZoo: A Standard API for Multi-Agent Reinforcement Learning」2.1 節・5 節・6 節. https://ar5iv.labs.arxiv.org/html/2009.14471

## 2. RLlib の複数 agent の Env は、観測の辞書に、次に行動する agent の分だけを入れる

- 確かめた日: 2026-12-13
- 確かめた手段: RLlib の文書（latest）を web 取得で読んだ。
- 分かったこと:
  - 「RLlib's MultiAgentEnv API」の「Observation, reward, and termination dictionaries」は、reset() と step() が返す観測の辞書に、次に行動する agent の観測だけを入れ、ほかの agent の観測は入れない、と書く。報酬と終了の辞書には、どの agent の鍵も入れられる。
  - 「Example: Turn-based environments」（三目並べ）は、reset() で先手の観測だけを、通常の step() で次に打つ側の観測だけを返す。エピソードが終わる step() では、両方の agent の観測を返している（例のコード）。
- 出典: Ray RLlib「Multi-agent environments」RLlib's MultiAgentEnv API・Example: Turn-based environments. https://docs.ray.io/en/latest/rllib/multi-agent-envs.html

## 3. EnvPool の非同期の形は、step を終えた Env の分だけを、Env の番号を添えて返す

- 確かめた日: 2026-12-13
- 確かめた手段: EnvPool の文書（latest の Python Interface）を web 取得で読んだ。
- 分かったこと:
  - 「Extended API」は、send(action, env_id) で行動を送り、recv() が step を終えた Env の番号と結果を返す、と書く。step(action, env_id) は、send してから recv を返すのと同じである。
  - 「Batch Size」は、非同期では、step を終えた Env の数が batch_size に達した時点で結果を返す、と書く。同期は、batch_size が num_envs に等しい特別な場合である。
  - Env の番号は、gym・gymnasium の形では info["env_id"] に入る（reset と step の両方）。
- 出典: EnvPool「Python Interface」Extended API・Batch Size・Data Output Format. https://envpool.readthedocs.io/en/latest/content/python_interface.html

4〜6 は、同じ課題を題材にした RFD0225 のグリルで、交代で行動するゲームの経験（Replay に積む 1 つの遷移）をだれが作るかについて調べた。

## 4. OpenSpiel の PyTorch 版の DQN は、agent 自身が、直前に行動した時点を覚えておき、次に呼ばれた時点とつないで遷移を積む

- 確かめた日: 2026-12-13
- 確かめた手段: GitHub の master の `open_spiel/python/pytorch/dqn.py` と `open_spiel/python/rl_environment.py` を web 取得で読んだ。取得の道具は行番号を返さないので、位置は関数名で示す。`open_spiel/python/algorithms/dqn.py` は 404 で取れなかった。
- 分かったこと:
  - `DQN.step` は、終局でなく、同時に行動する局面か自分の手番（`player_id` が `current_player()` と同じ）のときだけ行動を選ぶ。それ以外では、行動なしを返す。
  - 遷移は agent が作る。`step` の末尾で、渡された time_step と選んだ行動を覚え、次に `step` が呼ばれたときに、覚えていた行動があれば `add_transition` で 1 件積む。行動を選ばなかった呼び出しのあとの呼び出しでは、積まない。
  - 積む遷移の報酬は、次に渡された time_step の、自分の player の報酬 1 つである。相手の手番のあいだの報酬を足し合わせる処理は無い。次の観測と合法手も、次に渡された time_step の、自分の player のものである。
  - 終局の time_step でも、覚えていた行動があれば遷移を積み、終局の印を付けて、覚えていた時点を消す。
  - `rl_environment.py` の time_step は、全部の player の観測・合法手・報酬と、手番の player を持つ。`step` には、手番の player の行動を渡す。
  - agent の `step` を、どの time_step で、どの agent に対して呼ぶかの繰り返しの書き方は、読んだ 2 つのファイルには無い（未確認）。
- 出典: OpenSpiel `open_spiel/python/pytorch/dqn.py`（`DQN.step`・`add_transition`）、`open_spiel/python/rl_environment.py`（`get_time_step`・`step`）. https://github.com/google-deepmind/open_spiel

## 5. RLlib の複数 agent の Env は、行動していない agent の報酬を、同じ step の報酬の辞書で返せる

- 確かめた日: 2026-12-13
- 確かめた手段: RLlib の文書（latest）を web 取得で読んだ。
- 分かったこと:
  - 「Observation, reward, and termination dictionaries」は、ある agent の行動が、別の agent の報酬を引き起こしうると書く。報酬の辞書には、その step で行動していない agent の鍵も入れられる。
  - 交代制の例（三目並べ）は、勝ちが決まった step で、打った側と相手の両方の報酬を返す。
  - 行動していない agent に届いた報酬を、その agent の遷移にどうつなぐか（次の手番まで足し合わせるか）は、この文書には書かれていない（未確認）。
- 出典: Ray RLlib「Multi-agent environments」Observation, reward, and termination dictionaries・Example: Turn-based environments. https://docs.ray.io/en/latest/rllib/multi-agent-envs.html

## 6. Tianshou の MultiAgentPolicyManager は、行を agent の番号で分けて、それぞれの方策に渡す

- 確かめた日: 2026-12-13
- 確かめた手段: GitHub の v1.1.0 の `tianshou/policy/multiagent/mapolicy.py` を web 取得で読んだ。位置は関数名で示す。
- 分かったこと:
  - `process_fn` と `forward` は、観測に添えた agent の番号（`batch.obs.agent_id`）が自分の番号と同じ行だけを選んで、その agent の方策に渡す。自分の行が無い方策は、呼ばない。ダミーの観測は作らない。
  - 報酬は、agent ごとの列を持つ報酬から、その agent の列を取り出す。
  - 次の観測と報酬そのものを、どこでどう作るか（次の手番まで足し合わせるか、相手の手番の観測が次の観測になるか）は、このファイルには書かれていない（未確認）。
- 出典: Tianshou v1.1.0 `tianshou/policy/multiagent/mapolicy.py`（`process_fn`・`forward`・`learn`）. https://github.com/thu-ml/tianshou/blob/v1.1.0/tianshou/policy/multiagent/mapolicy.py
