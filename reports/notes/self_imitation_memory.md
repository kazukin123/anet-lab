# 作業ノート: 自己模倣の記憶の持ち方の事例

自己模倣（SIL とその後続）で、過去の良い軌跡をどう選んで持ち、どう更新に混ぜるかの外の事例。RFD0201（上位エピソード記憶と SIL の下限の損失）の「上位 16 本を持つ」形の先行例と、PPO 系に SIL を載せるときの原典の組み方と、上位だけを持つ器の実装の組み方を確かめるために調べた。項目 12・13 は、RFD0216 のために、記憶の遷移に掛ける目標の書き換えと損の事例を調べた。

## 1. GASIL は割引収益で上位 K 本の軌跡を持つ

- 確かめた日: 2026-11-28
- 確かめた手段: web 検索で論文を特定し、ar5iv の本文を web 取得で読んだ。
- 分かったこと:
  - 良い軌跡の記憶に、割引収益で上位 K 本のエピソードを持つ（§4.1）。入れ替えの規則は「上位 K 本を持つ」以上には書いていない。
  - 記憶の大きさは step 数で表し、1,000 と 10,000 から選ぶ（付録 A の Table 1）。Walker2d-v2 で 500 と 5,000 を比べ、大きくすると記憶の軌跡の収益の平均が下がると述べる（§5.5、図 7a）。
  - 記憶は GAIL 型の識別器の学習に使い、方策は識別器から作った報酬と環境の報酬を混ぜて PPO で学ぶ（§4.3、§5.1）。
  - 実験は 2D Point Mass、MuJoCo、報酬を 20 step ごとにまとめて渡す MuJoCo、観測に雑音を入れた Walker2d-v2。Atari の実験は無い（§5.2〜§5.4）。
  - 関連研究の節で、自己模倣の多くは方策の改善を保証するのに決定的な環境を要し、確率性の扱いは今後の課題とする（§2）。
  - SIL を比較の基準に使い（PPO+SIL）、GASIL のほうが良かったとする（§5.3）。
- 出典: Guo, Oh, Singh, Lee. "Generative Adversarial Self-Imitation Learning." arXiv 1812.00950. https://arxiv.org/abs/1812.00950

## 2. SIDP は割り引かない和の優先度つきキューで軌跡を持つ

- 確かめた日: 2026-11-28
- 確かめた手段: web 検索で論文と著者のスライドを特定し、ar5iv の本文を web 取得で読んだ。本文の後半（§5 以降と付録）は取得の道具が返した要約しか読めていない。
- 分かったこと:
  - 良い軌跡の記憶を、軌跡の報酬の合計（割り引かない）で並べた優先度つきキューで持つ。上位 k 本か、収益がしきい値を超えた軌跡を残す（§2.2）。新しい軌跡はキューのしきい値と比べて入れる（§2.2）。著者のスライドは、今の最小の収益を下回る軌跡は入れないと述べる。
  - 主な実験の大きさは 10 本（§3.1）。後半の要約によれば、1・5・10・25・50 本を比べている（§5.4）。
  - 記憶は、今の方策と記憶の軌跡の分布の Jensen-Shannon ダイバージェンスを小さくする自己模倣の項に使い、方策は PPO で学ぶ。複数の方策を Stein variational policy gradient で同時に学ぶ（§2.2、§2.3、§3）。
  - 実験は MuJoCo の移動課題（報酬をエピソードの終わりにまとめて渡す版など）と 2 次元の迷路。Atari は序論で動機として触れるだけで、実験は無い。
  - 自己模倣の限界として、環境が確率的だと、過去の上位 k 本を真似るだけでは最適方策に戻りにくいと、2 本腕のベルヌーイ・バンディットの例で述べる（§2.2）。
  - SIL を比較の基準に使う（§3.1 の表）。
- 出典: Gangwani, Liu, Peng. "Learning Self-Imitating Diverse Policies." ICLR 2019. https://arxiv.org/abs/1805.10309 。スライド: https://tgangwani.github.io/data/SID_slides.pdf

## 3. 上位の何本だけを持つ形は、方策ベースの自己模倣にある

- 確かめた日: 2026-11-28
- 確かめた手段: 項目 1・2 と、[SIL を価値ベースへ広げた手法のサーベイ](../survey/sil_value_based_lower_bound_survey_2026-11-24.md) の §4・§9 を突き合わせた。
- 分かったこと:
  - 価値ベースへ広げた手法（Optimality Tightening、EMDQN、Tang の下限 Q 学習、SAIL、GEM、DB-ADP）には、上位の何本だけを残す方式が見つからなかった（サーベイ §9）。
  - 方策ベースの自己模倣では、GASIL（割引収益で上位 K 本）と SIDP（割り引かない和で上位 10 本、最小より良いものを入れる）が、上位の軌跡だけを持つ記憶を使う。
  - RFD0201 の暫定の既定（外的報酬の和で上位 16 本、満ちたら最小を外す）は、物差しと本数の単位が SIDP に近い。上位の記憶と価値の下限の損失を組み合わせた事例は、調べた範囲では見つかっていない。
- 出典: 項目 1・2、[サーベイ](../survey/sil_value_based_lower_bound_survey_2026-11-24.md) §9。

## 4. 原典の SIL は PPO と組むとき、PPO の更新ごとに SIL の更新を 10 回足す

- 確かめた日: 2026-11-28
- 確かめた手段: ar5iv の論文の本文と付録、著者の公式実装の README を web 取得で読んだ。
- 分かったこと:
  - PPO+SIL の実験は MuJoCo の 6 課題、10 seed（§5.6、図 5）。Swimmer・Walker2d・Ant で PPO より良くなった。数は図だけで、本文に無い。
  - 報酬を 20 step ごとか終端でまとめて渡す版（遅延報酬）では、PPO も PPO+SIL も下がるが、PPO+SIL の PPO に対する差は大きくなった（§5.6、図 5 の下段）。
  - 設定（付録の Table 4）: PPO の 1 回の更新（batch）ごとに SIL の更新 10 回、SIL のバッチ 512、記憶の大きさ 50,000（単位は書いていない）、優先度の指数は {0.6, 1.0} から選ぶ、優先度の偏りの補正 0.1、SIL の損失の重み 0.1、SIL の価値の項の重み β は {0.01, 0.05} から選ぶ、エントロピーの重み 0。PPO 側は horizon 2048、10 epoch、ミニバッチ 64、γ 0.99、GAE λ 0.95。
  - SIL の損失（式 1・2）には新旧の方策の比が無い。SIL の更新を PPO の更新のあとに回すのかなど、順序は PPO 版では書いていない。A2C 版は、A2C の更新のあとに SIL の更新を M 回続ける（Algorithm 1）。
  - 組める理由として、SIL の目的は重要度の重みを持たず、学習者より良いふるまいならどれからでも学べる、と述べる（§5.5）。PPO は SIL の目的と理論の上で強いつながりは無いが、どちらも方策と価値を最適へ寄せるので補い合う、と述べ、実験で支える（§5.6）。
  - Atari の A2C+SIL で、序盤に活用しすぎて準最適に留まったゲーム（James Bond・Star Gunner）は、後半に SIL の更新の回数か重みを減らすと解消した。減らし方の予定は書いていない。自動で調整するのは今後の課題とする（§5.4）。
- 出典: Oh, Guo, Singh, Lee. "Self-Imitation Learning." ICML 2018. https://arxiv.org/abs/1806.05635 。公式実装: https://github.com/junhyukoh/self-imitation-learning

## 5. 2022 年以後の SIL の後続には、手続き生成の環境と PPO の上の手法がある

- 確かめた日: 2026-11-28
- 確かめた手段: web 検索で見つけ、arXiv の要旨のページを web 取得で読んだ。本文は読んでいない。
- 分かったこと:
  - Andres・Villar-Rodriguez・Del Ser（2022/11）: 自己模倣に内的動機づけ（好奇心型の探索）を組み合わせ、手続き生成の環境で、以前の自己模倣の手法より良く、内的動機づけだけと比べて標本効率が同等以上だったと主張する。学習器と環境の名は要旨に無い。
  - Andres・Zha・Del Ser（2023/11）: 自己模倣で再生する遷移の優先度の付け方と、優先度と汎化の要求で失われる多様性を補う変更を提案する。手続き生成のまれな報酬の環境 3 つ（MiniGrid と ProcGen を含む）で試し、MiniGrid-MultiRoom-N12-S10 で最良と主張する。
  - Chaudhary・Behera・Mondal（2026/03）: PPO の上の on-policy の自己模倣で、過去の報酬の高い状態と行動で方策の更新を導く。密な報酬では、最も報酬の高い軌跡の状態の訪れ方の分布へ最適輸送の距離で寄せ、まれな報酬では、成功した自分の軌跡を一様に再生する。MuJoCo、Animal-AI Olympics、PointMaze で試し、自己模倣の比較手法より速く収束したと主張する。要旨は Oh らの SIL を名指ししていない。
- 出典: Andres ほか "Towards Improving Exploration in Self-Imitation Learning using Intrinsic Motivation." arXiv 2211.16838. https://arxiv.org/abs/2211.16838 。Andres ほか "Enhanced Generalization through Prioritization and Diversity in Self-Imitation Reinforcement Learning over Procedural Environments with Sparse Rewards." arXiv 2311.00426. https://arxiv.org/abs/2311.00426 。Chaudhary ほか "Match or Replay: Self Imitating Proximal Policy Optimization." arXiv 2603.27515. https://arxiv.org/abs/2603.27515

## 6. 上位だけを持つ器は、汎用の Replay の書き込みと入れ替えの規則を差し替えて作る例がある

- 確かめた日: 2026-11-29
- 確かめた手段: TorchRL の文書、Reverb の README、SIL の公式実装を web 取得で読んだ。
- 分かったこと:
  - TorchRL の Replay は、器（storage）・抽選（sampler）・書き込み（writer）を組み合わせて作る。`TensorDictMaxValueWriter` は、順位の鍵（`rank_key`、既定は次の報酬）で上位の要素を残す書き込みで、器と抽選はほかの Replay と同じ部品を使う。多次元の器には使えないので、軌跡は 1 要素として持つ必要がある。満ちたときに最小を外すことは本文に無く、文書の例の動きから読める範囲である。既定の書き込みが古い順の上書きかは、文書では確かめていない。
  - Reverb の Table は、抽選の規則と取り除く規則（Uniform・Prioritized・FIFO・LIFO・MaxHeap・MinHeap から選ぶ）と最大の件数を持つ。MinHeap は最小の優先度の項目を選ぶので、取り除く規則にすれば最小から外れる。上位 K 本を持つ使い方は README に書いていない。Linux だけに対応する。
  - SIL の公式実装は、baselines の segment tree と割引の計算だけを借り、Replay（ring で古い slot から上書き）と優先度つきの包みを同じファイルに自分で書く。正の報酬を 1 つでも含むエピソードだけを入れ、入れるときに割引収益を計算し、遷移ごとに観測・行動・割引収益だけを持つ。次の観測と終端の旗は持たない。フレームの重ねも、入れるときに自分で行う。
- 出典: TorchRL "TensorDictMaxValueWriter" https://docs.pytorch.org/rl/stable/reference/generated/torchrl.data.replay_buffers.TensorDictMaxValueWriter.html 、"Replay Buffers" https://docs.pytorch.org/rl/stable/reference/data_replaybuffers.html 。Reverb README https://github.com/google-deepmind/reverb 。SIL 公式実装 https://github.com/junhyukoh/self-imitation-learning/blob/master/baselines/common/self_imitation.py

## 7. 原典の SIL（A2C、Atari）は、記憶に入れるかを切る前の報酬で決め、収益は符号に切った報酬で計算する

- 確かめた日: 2026-11-30
- 確かめた手段: 著者の公式実装（master）を取得して読んだ。論文の Algorithm 1 は arXiv の本文で読んだ。
- 分かったこと:
  - Atari の環境は、報酬を切らず、命の喪失でエピソードを切らない設定で作る（`baselines/a2c/run_atari_sil.py` の 16 行）。A2C の学習には符号に切った報酬を渡し、SIL には切る前の報酬を渡す（`baselines/a2c/a2c_sil.py` の `Runner.run`、115〜118 行）。
  - SIL の記憶に入れる収益 R は、符号に切った報酬の γ 0.99 の割引和で、本当のゲームの終わりまで計算する（`baselines/common/self_imitation.py` の `add_episode`。報酬を切る関数は `a2c_sil.py` の 68〜70 行で `np.sign` を渡す）。
  - 記憶に入れるのは、切る前の報酬が 1 回でも正だったエピソードだけ（同ファイルの `update_buffer`、266〜278 行）。論文の Algorithm 1 は全エピソードを入れる形で、この絞り込みはコードにだけある。
  - 記憶は遷移の数で古いものから外す ring（10^5 遷移）で、収益の順位では外さない。抽選の優先度は (R − V) を下側で切った値。切る前の報酬の和は、ログと最良の報酬の記録にだけ使う。
- 出典: Oh, Guo, Singh, Lee. "Self-Imitation Learning." ICML 2018. https://arxiv.org/abs/1806.05635 。公式実装: https://github.com/junhyukoh/self-imitation-learning

## 8. Go-Explore の archive は、切る前のゲームの点で上書きを決め、同じ点なら短い軌跡を残す

- 確かめた日: 2026-11-30
- 確かめた手段: arXiv の 2019 年版と Nature 版の本文、公式実装（uber-research/go-explore と atari-reset）を取得して読んだ。
- 分かったこと:
  - 2019 年版は、セルに保存した軌跡を、累計の点が高い新しい軌跡で上書きし、同じ点なら短い軌跡で上書きする（arXiv 1901.10995 の §2.1.5、p.8）。コードも点、長さの順で比べる（`robustified/goexplore_py/goexplore.py` と `policy_based/goexplore_py/archives.py` の `should_accept_cell`）。
  - archive の点は切る前の報酬の和である。復元を使う版は、報酬を切る包みを付けない環境の報酬をそのまま足す。方策を学ぶ版は、archive の点に環境の生の報酬を使い、切る・倍率を掛けるのは方策に渡す報酬だけ（`policy_based/goexplore_py/ge_wrappers.py`）。Nature 版の Methods は、方策に渡す報酬を [−2, 2] に切ると書く（p.21）。
  - 実演から方策を頑健にする段（Backward Algorithm）では、2019 年版は報酬を [−1, 1] に切り、Pitfall だけは小さな罰が多すぎるので 0.001 倍にする（§A.7.3、p.30）。Nature 版は切る代わりに倍率を掛け、倍率は 10 を実演の全 step の割引収益の絶対値の平均で割った値にする（補足の Backward Algorithm、p.44）。本文は、ふつうの切り方は小さな報酬を強調しすぎると述べる（p.6）。公開の起動スクリプトは倍率の方を使う（`robustified/phase2_atari.sh`）。
  - この段でも、実演と比べる点は切る前の点で数える（atari-reset の `wrappers.py`）。
- 出典: Ecoffet ほか "Go-Explore: a New Approach for Hard-Exploration Problems." arXiv 1901.10995. https://arxiv.org/abs/1901.10995 。Ecoffet ほか "First return, then explore." Nature 2021（arXiv 2004.12919）。https://arxiv.org/abs/2004.12919 。公式実装: https://github.com/uber-research/go-explore 、https://github.com/uber-research/atari-reset

## 9. DTSIL は、状態の塊ごとに 1 本の軌跡を持ち、報酬の和が高いか、同じ和で短い軌跡に替える

- 確かめた日: 2026-11-30
- 確かめた手段: arXiv 1907.10247 の本文と NeurIPS 2020 の補足を取得して読んだ。コードは、第一著者の名前の GitHub にある迷路の版だけを読んだ（論文からのリンクは無い）。
- 分かったこと:
  - 状態の埋め込みの塊ごとに最良の 1 本を持ち、その塊で終わる部分の軌跡が、報酬の和が高いか、同じ和で step が少なければ替える（補足の §A.3 の Algorithm 3、p.3。本文の §2.2、p.3）。活用のときは報酬の和が上位の項目から選び、Montezuma では上位 10 とする（補足の §C.2）。
  - 真似る報酬は、Atari では環境の報酬を f(r) = 2·clip(r, 0, 1) にしたものに、次の実演の状態に着いたときの 0.1 を足す（補足の §C.2、p.9）。arXiv の第 1 版は 2·clip(r, −1, 1) と書く。迷路などでは f(r) = r。
  - 順位に使う報酬の和が切る前の報酬かは、論文に書いていない。Atari のコードは公開されておらず、確かめられなかった。迷路のコードは、切る前の報酬の和で替える（`Maze/traj_buffer.py` の `Buffer.add_episode`）。
- 出典: Guo ほか "Memory Based Trajectory-conditioned Policies for Learning from Sparse Rewards." NeurIPS 2020（arXiv 1907.10247）。https://arxiv.org/abs/1907.10247 。補足: https://papers.nips.cc/paper_files/paper/2020/file/2df45244f09369e16ea3f9117ca45157-Supplemental.pdf 。迷路のコード: https://github.com/guoyijie/DTSIL

## 10. 自己模倣の系統で、報酬を切る・切らないを比べた報告は見つからなかった

- 確かめた日: 2026-11-30
- 確かめた手段: 下の論文の本文を取得して、報酬の切り方の記述を探した。
- 分かったこと:
  - 自己模倣・価値の下限・エピソード記憶の系統で、記憶の順位や収益について、報酬を切る・切らないを比べた実験は見つからなかった。本文を探して切り方の記述が無かったのは、Tang の下限 Q 学習（連続制御だけ）、GASIL、Self-Imitation Learning by Planning、Learning Self-Imitating Diverse Policies、Optimality Tightening、GEM（Atari の切り方は未確認）、MFEC など。
  - EMDQN は、記憶に入れる収益を [−1, 1] に切った報酬で計算する（arXiv 1805.07603 の §4、p.4）。SAIL も ALE の報酬を切り、足す項も [−1, 1] に切る（arXiv 2012.11989 の §4.1）。どちらも切らない場合と比べていない。
  - NEC は報酬を切らない。切ると大きな報酬と小さな報酬の区別が無くなるので、パラメトリックな学習者は大きな報酬を無視しがちだと述べる（arXiv 1703.01988 の §4、p.6）。手法どうしの比較で、切り方だけを変えた実験ではない。
  - 系統の外では、DQfD が、切った DQN には 25,000 の報酬を 10 より好む理由が無い（Private Eye）として、sign(r)·log(1+|r|) に変える（arXiv 1704.03732、p.5）。Ape-X DQfD は、切ると Bowling でピンを 1 本倒す投げ方がどれも最適になると述べる（arXiv 1805.11593 の §3.2）。
- 出典: Lin ほか "Episodic Memory Deep Q-Networks." arXiv 1805.07603. https://arxiv.org/abs/1805.07603 。Ferret ほか "Self-Imitation Advantage Learning." arXiv 2012.11989. https://arxiv.org/abs/2012.11989 。Pritzel ほか "Neural Episodic Control." arXiv 1703.01988. https://arxiv.org/abs/1703.01988 。Hester ほか "Deep Q-learning from Demonstrations." arXiv 1704.03732. https://arxiv.org/abs/1704.03732 。Pohlen ほか "Observe and Look Further: Achieving Consistent Performance on Atari." arXiv 1805.11593. https://arxiv.org/abs/1805.11593

## 11. SAIL の Montezuma の比較は、RND の設定を Taiga らのまま使い、SAIL と RND と n-step 3 を組んだ版が最終 5,180 だった

- 確かめた日: 2026-11-30
- 確かめた手段: arXiv 2012.11989 の ar5iv の本文（§1〜§5 と図 8 の説明文）を web 取得で読んだ。図そのものは見ていない。§6 以降は取得の道具の要約しか読めていない。
- 分かったこと:
  - Montezuma で比べたのは IQN・RND-IQN・SAIL-IQN と、SAIL-IQN に RND と n-step 3 を足した版である。最終の値は IQN 0（期間の平均も 0）、RND-IQN 161（同 45）、SAIL-IQN 833（同 513）、SAIL と RND と n-step 3 の版 5,180。最後の版の期間の平均は書いていない（§4.4、図 8 の説明文。SAIL-IQN の 833 は §4.3 の表 2 にもある）。
  - 著者は、SAIL と RND と n-step 3 の版が、Taiga らの報告で最も高い RND-Rainbow と並ぶと書く（§4.4、図 8 の説明文）。
  - RND のコードとハイパーパラメータは Taiga らのものを使い、Rainbow に合わせて調整された値を、公平のためにすべての RND の Run でそのまま使ったと書く。IQN に合わせて調整し直していない（§4.4）。
  - 全ゲームの比較で、SAIL-IQN は RND-IQN に対して平均 +72.2%・中央値 +28.2% の相対の改善だった。図に示さない結果として、RND を IQN に足すと Montezuma と Venture では大きく伸びるが、中央値では IQN に対して −0.2% だったと書く（§4.4、図 7）。
  - 主な SAIL-IQN の実験は、IQN の原典の設定（n-step を使わない）で、PER も使わない。n-step 3 は RND と組んだ版だけである（§4.3・§4.4）。著者は、SAIL-IQN が優先度つきの抽選も n-step も使わずに Rainbow を上回ったと書く（§4.3）。分位点のどこに足す項を掛けるかは本文に見つからなかった。
  - 値は 1M step ごとに 200 回集め、seed で平均する（§4.1）。step がフレームか agent step かは書いていない。図 8 の seed の数は書いていない（部分集合の比較は 6、全ゲームは 3 とだけ書く。§4.1）。
  - 収益 G の計算に切った報酬を使うかは本文に書いていない。報酬は ALE のとおり切り、足す項を [−1, 1] に切るとだけ書く（§4.1）。G は replay の各遷移に欄を持ち、エピソードが終わったときに書き込む（§3 の Algorithm 1）。
  - 同じ機材で、IQN は平均 100 fps、SAIL-IQN は 95 fps、RND-IQN は 45 fps だった（§4.4）。
- 出典: Ferret, Pietquin, Geist. "Self-Imitation Advantage Learning." AAMAS 2021（arXiv 2012.11989）。https://ar5iv.labs.arxiv.org/html/2012.11989

## 12. SAIL の公式実装（IQN 版）は、足す値を n-step でまとめた報酬に 1 回だけ足す

- 確かめた日: 2026-12-02
- 確かめた手段: google-research の `sail_rl/agents/sail_iqn.py` の `_build_target_quantile_values_op` を web 取得で読んだ。`cumulative_gamma` の定義と、gin の設定は読んでいない。RFD0216（上位エピソード記憶を SAIL の形でも学べるようにする）のグリルで、SAIL と n-step の組み方を確かめるために調べた。
- 分かったこと:
  - 足す値は、target の網で今の状態（replay の状態）を評価した Q から作る。取った行動の Q と、その遷移が持つ収益の大きいほうから、全行動の Q の最大を引く。
  - 切る幅が正なら、その差を [−切る幅, 切る幅] に切ってから α を掛ける。切る幅が 0 以下なら切らない。
  - 足す値は、replay が返す報酬（Dopamine では n-step でまとめた報酬）に 1 回だけ足し、目標の分位点の数だけ同じ値を並べる。割引は、まとめた割引率に終端の印を掛けたものを、次の状態の分位点に掛ける。
  - 次の状態の行動は、target の網の Q の最大で選ぶ。
- 出典: google-research/google-research の `sail_rl`。https://github.com/google-research/google-research/tree/master/sail_rl

## 13. DQfD は、手本の遷移にだけ、手本の行動の Q をほかの行動より幅 0.8 以上高くする損を掛ける

- 確かめた日: 2026-12-02
- 確かめた手段: arXiv 1704.03732 の PDF の p.3〜6 と補足（p.10）を読んだ。RFD0216 のグリルで、記憶の行に幅つき損を掛ける案の事例を確かめるために調べた。
- 分かったこと:
  - 損は J_E(Q) = max_a [Q(s, a) + l(a_E, a)] − Q(s, a_E) で、a_E は手本の行動、l は a = a_E のとき 0、それ以外で正の幅である（p.3〜4）。幅は 0.8、この損の重みは 1.0（補足、p.10）。
  - この損は手本の遷移にだけ掛け、自分で集めた遷移には掛けない。ほかの損（1-step と n-step の TD、L2 の正則化）は両方に掛ける（p.4）。n-step は 10（補足、p.10）。
  - 著者が挙げる理由は、手本は状態と行動の狭い範囲しか覆わず、取られていない行動の Q は根拠になるデータが無いので、TD だけで学ぶと、その根拠の無い値の最大へ向けて更新してしまうことである。幅つきの損は、取られていない行動の値を妥当な範囲に留め、greedy の方策を手本に倣わせる、と書く（p.3〜4）。
  - 損を外した比較は Montezuma's Revenge と Q-Bert の 2 ゲームで、幅つきの損を外しても、n-step の TD を外しても、学習中の報酬が下がった（p.5〜6、図 2）。幅つきの損を交差エントロピーに替えた手法（ADET）は、この 2 ゲームで DQfD より低かった（p.6）。値は図だけで、読み取っていない。
  - 手本は人が遊んだ記録で、Replay に消さずに持ち続ける。学習の前に手本だけで 75 万回更新する（p.4、補足 p.10）。報酬は切らず、sign(r)·log(1+|r|) に変える（p.5）。
  - 自分で集めた上位のエピソードに幅つきの損を掛けた事例は、この論文に無い。
- 出典: Hester ほか "Deep Q-learning from Demonstrations." AAAI 2018（arXiv 1704.03732）。https://arxiv.org/abs/1704.03732

## 14. Reverb は、抽選された回数が上限に達した項目を消す。年齢で消す設定は見当たらない

- 確かめた日: 2026-12-05
- 確かめた手段: google-deepmind/reverb の README と `reverb/server.py` の `Table.__init__` の説明を web 取得で読んだ。C++ の実装（`table.cc`）と rate limiter の実装は読んでいない。RFD0218（同じ点なら短いエピソードを残す）のグリルで、記憶の枠に寿命を置く案の事例を確かめるために調べた。
- 分かったこと:
  - `Table` は `max_times_sampled`（既定 0）を持つ。項目が抽選された回数がこの値に達すると、その項目を表から消す。1 未満は上限なしを表す。`Table.queue()` と `Table.stack()` はこの値を 1 にして、1 回引いたら消える形を作る（`server.py`）。
  - 抽選に使う選び方と、満ちたときに取り除く選び方は、どちらも同じ selector の中から選ぶ。Uniform、Prioritized、Fifo、Lifo、MinHeap、MaxHeap がある（README）。優先度の最小のものを取り除く形は MinHeap で作る。
  - 項目が表に入ってからの時間や step 数で取り除く引数は、README と `server.py` には見当たらなかった。古さで取り除く形は、取り除く選び方に Fifo を選ぶことで作る。
  - README は `max_times_sampled` を rate limiter の説明の中で述べ、`server.py` は表の引数として述べる。持ち主がどちらかは、C++ の実装を読んでいないので未確認である。
  - 抽選の回数の上限と、同じ優先度の中で短い軌跡を残す規則を組み合わせた例は、ここには無い。
- 出典: google-deepmind/reverb の README。https://github.com/google-deepmind/reverb ／ `reverb/server.py`。https://github.com/google-deepmind/reverb/blob/master/reverb/server.py
