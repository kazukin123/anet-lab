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
