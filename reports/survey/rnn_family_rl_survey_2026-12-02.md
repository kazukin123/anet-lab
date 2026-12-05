# Survey: RNN 系（再帰型のネットワーク）の歴代と最新の動向、深層強化学習での使い方

Date: 2026-12-02
Scope: 再帰型のニューラルネットワーク（RNN）について、4 つの問いに答える。(1) 歴代の主要な RNN（Elman・Jordan、LSTM とその改良、GRU、そのほか）は何を解いてきたか。(2) 近年の線形の再帰と状態空間モデル（SSM）の系統（S4・S5・LRU・Mamba・RWKV・Griffin・xLSTM・minLSTM／minGRU など）は何を変え、強化学習（RL）でどう評価されたか。(3) 深層 RL での使い方（DRQN、R2D2 とその後続、recurrent PPO、Recurrent Model-Free RL の知見）と、frame stack・Transformer の記憶・部分観測の比較基盤との比べられ方。(4) 実装の要点（隠れ状態の持ち回り、エピソードの境での初期化、系列の取り出し方、BPTT の長さ、並列の環境ごとの状態）と、公開実装（CleanRL、Stable-Baselines3 contrib、Acme、SEED RL、Dopamine、TorchRL ほか）での扱い。批判と懸念は別の節に分ける。

読み方: 本文は「主張（筆者の要約）→ 出典の位置」の順で書く。原文の逐語は著作権への配慮から §4.1 の 1 か所に絞り、ほかは要約と位置（節・表・図・頁、コードはファイルと行）で示す。出典の層は【査読】（査読のある会議・雑誌）、【arXiv】（arXiv・技術報告・学位論文のみ）、【公式コード】、【公式文書】、【blog】（ICLR Blog Track）、【issue】（GitHub の issue）に分け、各項に書く。被引用数は 2026-12-02 に取得し、S2 は Semantic Scholar（括弧内は influential）、OA は OpenAlex の値である。どちらも取れなかったものは「未取得」とした。調査は観点ごとに 4 本のサブエージェント（歴代の RNN、線形の再帰と SSM、深層 RL での使い方、公開実装）で行い、本冊で統合した。§4.1 の逐語は本冊で arXiv の要旨と照らした。

## 目次

1. [1. 対象の問いと結論](#1-対象の問いと結論)
   - [1.1 結論](#11-結論)
   - [1.2 調べ方](#12-調べ方)
2. [2. 歴代の主要な RNN](#2-歴代の主要な-rnn)
   - [2.1 一覧](#21-一覧)
   - [2.2 Elman と Jordan](#22-elman-と-jordan)
   - [2.3 勾配の消失と BPTT](#23-勾配の消失と-bptt)
   - [2.4 LSTM の原典](#24-lstm-の原典)
   - [2.5 LSTM の改良](#25-lstm-の改良)
   - [2.6 GRU と LSTM との比較](#26-gru-と-lstm-との比較)
   - [2.7 変種の大規模比較](#27-変種の大規模比較)
   - [2.8 そのほかの再帰の型](#28-そのほかの再帰の型)
   - [2.9 Transformer が問題にした点](#29-transformer-が問題にした点)
3. [3. 線形の再帰と状態空間モデル](#3-線形の再帰と状態空間モデル)
   - [3.1 系統と何を変えたか](#31-系統と何を変えたか)
   - [3.2 online の RL の記憶としての評価](#32-online-の-rl-の記憶としての評価)
   - [3.3 world model とオフラインの RL での評価](#33-world-model-とオフラインの-rl-での評価)
4. [4. 深層 RL での使い方と比べられ方](#4-深層-rl-での使い方と比べられ方)
   - [4.1 DRQN](#41-drqn)
   - [4.2 A3C と IMPALA](#42-a3c-と-impala)
   - [4.3 R2D2](#43-r2d2)
   - [4.4 R2D2 の後続](#44-r2d2-の後続)
   - [4.5 recurrent PPO](#45-recurrent-ppo)
   - [4.6 Recurrent Model-Free RL の知見](#46-recurrent-model-free-rl-の知見)
   - [4.7 Transformer の記憶との比較](#47-transformer-の記憶との比較)
   - [4.8 部分観測の比較基盤](#48-部分観測の比較基盤)
   - [4.9 frame stack との比べ方の整理](#49-frame-stack-との比べ方の整理)
5. [5. 実装の要点と公開実装](#5-実装の要点と公開実装)
   - [5.1 要点ごとのやり方](#51-要点ごとのやり方)
   - [5.2 公開実装の比較表](#52-公開実装の比較表)
   - [5.3 実装ごとの補足](#53-実装ごとの補足)
6. [6. 批判と懸念](#6-批判と懸念)
   - [6.1 RNN 一般への批判](#61-rnn-一般への批判)
   - [6.2 線形の再帰と SSM への批判](#62-線形の再帰と-ssm-への批判)
   - [6.3 深層 RL の記憶への懸念と効かなかった報告](#63-深層-rl-の記憶への懸念と効かなかった報告)
   - [6.4 公開実装の既知の問題](#64-公開実装の既知の問題)
7. [7. 総合評価](#7-総合評価)
8. [8. 調査の限界](#8-調査の限界)
9. [9. 出典の一覧](#9-出典の一覧)

## 1. 対象の問いと結論

### 1.1 結論

- **(1) 歴代の RNN**: Elman（1990）は隠れ層の写しを次の時刻へ入れる文脈ユニットで、時間を入力ベクトルの並びとして表す方法の難点（緩衝・長さの上限・位置のずれ）を避けた。Jordan（1986）は出力から状態ユニットへの再帰で行為の系列順序を扱った。Hochreiter（1991）と Bengio ら（1994）が勾配の消失を示し、LSTM（1997）は重み 1 の自己結合（CEC）と乗算ゲートで 1000 step の遅れを解いた。忘却ゲート（2000）は区切りのない入力で状態が際限なく大きくなる問題を、peephole（2000・2002）はゲートがセルを見られない問題を、全勾配の学習（2005）は打ち切った近似勾配の問題を解いた。GRU（2014）はゲート 2 つの簡素な形で、LSTM との優劣は課題しだいとされた。8 変種・1 万構造の比較でも、標準の LSTM を一貫して上回る形は無かった。残った最大の弱点は、逐次の計算で系列方向に並列化できないことで、Transformer の原典はこれを動機に挙げた（§2）。
- **(2) 線形の再帰と SSM**: 再帰を線形（多くは対角）にして、学習時は畳み込みか parallel scan で系列方向に並列に計算し、推論は 1 step あたり定数の計算とメモリの再帰で回す形が共通する。Mamba 以降は遷移を入力の関数にした（選択的 SSM、ゲート付きの線形再帰）。RL の評価は割れている。POPGym（2023、PPO）では S4D が 13 モデル中の最下位、線形注意も下位で、GRU が最良だった。エピソードの境で状態を初期化できる scan にした S5（Lu ら 2023）は、POPGym の一部と bsuite で GRU・LSTM を上回り 5〜6 倍速かった。LRU は PyBullet の部分観測で LSTM と同程度だった（Lu ら 2024）。world model（R2I、Drama）とオフラインの行動モデル（LRAM の xLSTM・Mamba）でも有利な報告がある。一方で、PARITY 型の課題では LSTM、Pendulum の課題では GRU が上回った例があり、勝ち負けは課題で変わる（§3、§6.2）。
- **(3) 深層 RL での使い方**: DRQN（2015）は 1 フレーム＋LSTM が frame stack の代わりになることを示したが、系統的な利点は無いと結論した。R2D2（2019）は replay に固定長の系列と行動時の隠れ状態を保存し、先頭を burn-in に使って状態の古さを抑えた。Atari でも LSTM を外した版を大きく上回った（査読中の版の値で、中央値 1686.9% 対 633.9%）。後続の Agent57・MEME は系列を 160 に伸ばし、MEME は burn-in を 0、積むフレームを 1 にした。recurrent PPO は frame stack を 1 にして使われ、CleanRL の公表値では 4 枚積んだ版を 3 ゲームとも下回る（文書が直接比べたものではない）。Ni ら（2022）は、設計を詰めた再帰の model-free RL が 21 環境中 18 で専用手法と同等以上だと報告した。Transformer の記憶は、記憶の長さでは LSTM を上回るが、長期の credit assignment は改善せず、短期の課題ではサンプル効率で劣る報告がある（Ni ら 2023）。POPGym と Memory Gym の終わりのない課題では GRU が最良だった（§4）。
- **(4) 実装の要点**: 公開実装は 3 つの型に分かれる。(a) on-policy で rollout の先頭の状態だけを保存し、env 単位の minibatch で全 step を計算し直す（CleanRL、PureJaxRL、IMPALA）。(b) 全 step か系列の先頭の状態を保存し、エピソードの境で系列を切って 0 詰めと mask をかける（SB3 contrib、RLlib、Sample Factory）。(c) replay に固定長・重なり付きの系列と先頭の状態を保存し、burn-in で温めてから損失を取る（Acme・SEED RL の R2D2、TorchRL の部品）。境での初期化は、各 step の前に (1 − done) を掛けるか、is_init や reset の印で 0 に戻す形がほとんどで、scan 型は reset を結合演算に組み込む。BPTT の既定は 20（RLlib）〜160（Agent57・MEME）と幅がある。Dopamine には再帰型の agent が無い（§5）。

### 1.2 調べ方

- 論文は arXiv・会議録・雑誌の PDF を文字に起こして読んだ。一部（Ni ら 2022、AMAGO、POPGym Arcade、CleanRL の blog の数値）は web の要約ツール経由か要旨だけで、その旨を各項に書く。
- R2D2 の論文は OpenReview が自動取得を拒んだため、査読中の版（匿名）だけを読んだ。最終版の数値とは異なる可能性がある（§8）。
- 公開実装は GitHub の raw ファイルを commit を固定して読み、何も実行していない。行番号はその commit のものである。
- 被引用数は S2 の API が 429 を返すことが多く、取れなかったものは OA で補った。OA は arXiv 版と会議版を別の記録にすることがあり、そのときは両方を書く。

## 2. 歴代の主要な RNN

### 2.1 一覧

| 型（年） | 何を解いたか | 主な出典 |
|---|---|---|
| Jordan network（1986） | 行為の系列順序を、出力から状態ユニットへの再帰を持つ力学系として学ぶ | [Jordan TR (1986/05), 要旨・p.9] |
| Elman network（1990） | 時間を入力の並びとして表す難点を、隠れ層の写し（文脈ユニット）で避ける | [Elman CogSci (1990/03), pp.180–184] |
| BPTT・truncated BPTT（1990） | 再帰網の勾配の計算と、走り続ける網のための打ち切り | [Werbos ProcIEEE (1990/10), §III]、[Williams-Peng NC (1990/12), 要旨] |
| LSTM（1997） | 勾配の消失。CEC とゲートで長い遅れを学ぶ | [LSTM NC (1997/11), §3–§5] |
| 忘却ゲート（2000） | 区切りのない入力で内部状態が際限なく大きくなる | [Gers NC (2000/10), 要旨] |
| peephole（2000・2002） | ゲートがセルの状態を見られず、精密なタイミングを学べない | [Gers JMLR (2002/08), §3] |
| 全勾配の LSTM・BLSTM（2005） | 打ち切った近似勾配をやめ、標準の BPTT で学ぶ | [Graves NN (2005/07), §III] |
| GRU（2014） | LSTM に似た働きを、ゲート 2 つの簡素な形で | [Cho EMNLP (2014/09), §2.3] |
| QRNN・SRU・IndRNN（2016〜2018） | 逐次の計算の遅さ、深く積んだときの勾配の減衰 | [QRNN arXiv (2016/11), 要旨]、[SRU EMNLP (2017/09), 要旨]、[IndRNN CVPR (2018/03), 要旨] |

### 2.2 Elman と Jordan

Elman は、時間を入力ベクトルの上の空間的な並びとして表すと、入力を溜める緩衝が要り、長さに上限ができ、同じ型の系列でも位置がずれると離れたベクトルになると論じた。【査読】[Elman CogSci (1990/03), pp.180–181]

提案は Jordan の網を改変したもので、隠れ層の活性を重み 1.0 で固定した一対一の結合で文脈ユニットへ写し、次の時刻に入力と一緒に隠れ層へ入れる。学習は各時刻の通常の誤差逆伝播である。【査読】[Elman CogSci (1990/03), pp.182–184・図 1・図 2]

実験は 4 つで、時間版の XOR、子音と母音の規則の文字列、区切りのない文字の列からの「単語」の発見、語順からの品詞の分化である。たとえば単語の実験（15 語・4,963 文字・隠れ 20）では、語の頭で予測の誤差が高く語の中で下がり、誤差が語の境界の手がかりになった。語順の実験（29 語・隠れ 150）では、隠れ層の表現の階層クラスタリングが名詞と動詞、有生と無生などに分かれた。【査読】[Elman CogSci (1990/03), pp.185–199・図 3〜7]

Jordan の網は、系列の間は一定の「プラン」ユニットと「状態」ユニットを入力とし、状態ユニットは自分自身と出力から再帰の入力を受ける。再帰の結合は固定し、出力の関数だけを学習する。音声の調音結合に当てたシミュレーションを示す。読んだ写しは OCR が荒く、1997 年の書籍版の本文と実験の詳細は確かめていない。【arXiv（技術報告）】[Jordan TR (1986/05), 要旨・p.9・図 2・図 3]

### 2.3 勾配の消失と BPTT

Hochreiter は RTRL と時間方向の展開のそれぞれで誤差の逆流を解析し、出力がある重みに依存する度合いが重みと活性化関数の微分の積で決まり、その積が指数的に減るか増えると示した。対策として、勾配への寄与が同じ程度に保たれる網の構成（定数の誤差の逆流、長期の記憶）を挙げた。【arXiv（学位論文）】[Hochreiter 修論 (1991/06), 第 2 章 §2.3・第 4 章]

Bengio らは、情報を雑音に強く保持（latch）しているとき、過去の状態に対する勾配が時間とともに 0 に近づくことを示した。雑音に強い保持と勾配降下での効率的な学習はトレードオフになる。単一の再帰ニューロンの実験では、系列長 T を大きくすると収束が極めて難しくなった。【査読】[Bengio TNN (1994/03), §3・§4 定理 4・§6]

Pascanu らは、線形化した場合に再帰重み行列の最大固有値の絶対値が 1 より小さいことが消失の十分条件、1 より大きいことが爆発の必要条件だと整理した。対策として勾配のノルムの clipping と、消失を抑える正則化項を出した。時間順序の課題では、clipping と正則化を併せた形が長さ 200 まで成功率 100% だった。【査読】[Pascanu ICML (2013/02), §2.1・§3.2・§3.3・§4.1・図 7]

BPTT は Werbos が解説の形で整理した。データが複数の系列からなるときは系列ごとに BPTT して重みを更新すればよいが、それは実時間の学習とは別物だと書く。【査読】[Werbos ProcIEEE (1990/10), §III・§IV.C]

Williams と Peng は、リセットされずに走り続ける網のための BPTT の変種を、エポック単位の BPTT と truncated BPTT の中間の形として出した。要旨の書き方からは、truncated BPTT 自体はこれ以前から使われていた。本文は読めておらず、打ち切りの長さと更新の間隔の定式は確かめていない。【査読】[Williams-Peng NC (1990/12), 要旨]

### 2.4 LSTM の原典

LSTM は、再帰的な逆伝播で長い時間の情報を保つよう学習させると、誤差の逆流が不十分で減衰し、非常に時間がかかるという問題に向けて作られた。【査読】[LSTM NC (1997/11), 要旨・§3.1]

中心は、自己結合の重みが 1.0 の線形ユニットで誤差を一定に保つ「一定誤差の回転木馬（CEC）」と、それを守る乗算ゲートである。入力ゲートは無関係な入力から CEC を守り、出力ゲートはいま無関係な記憶の内容から他のユニットを守る。原典の版には忘却ゲートが無い。学習は RTRL の変種で、セルの入力に届いた誤差はそれ以上時間を遡らせない打ち切りを入れ、1 時刻・1 重みあたりの計算量を O(1) にした。【査読】[LSTM NC (1997/11), §3.2.2・§4.1–4.6・§7]

実験では、埋め込み Reber 文法（150 試行で失敗 2 回）、最小の遅れが 1000 step で妨害記号が 1000 個の課題（成功までの訓練系列 49,000）、加算問題（T=1000 まで、2,560 のテスト系列で誤り 0〜1 件）などを解き、BPTT と RTRL では 1000 step の遅れが解けないと書く。【査読】[LSTM NC (1997/11), §5・表 1・表 3・表 7]

### 2.5 LSTM の改良

**忘却ゲート**: Gers らは、区切りのない連続した入力の流れを与えると LSTM の内部状態が際限なく大きくなって網が破綻しうるとし、セルが自分をリセットすることを学べる忘却ゲートを足した。標準の LSTM はベンチマークの連続版に失敗し、忘却ゲート付きは解いた。本文は読めず、要旨と後続論文の記述による。【査読】[Gers NC (2000/10), 要旨]、[Greff TNNLS (2017/10), §III-A]

**peephole**: Gers らは、従来の LSTM ではゲートが CEC を直接見られず、出力ゲートが閉じている間はゲートが制御すべき状態を観測できないと指摘し、CEC から同じブロックのゲートへの重み付きの結合を足した。周期関数の生成では、peephole 付きは全ての目標で完全で安定した解を得たが、peephole なしは 1 つしか解けず、忘却ゲートなしは 2 周期を超えて予測できなかった。初出の IJCNN 2000 の論文は本文を確かめておらず、Greff らの記述による。【査読】[Gers JMLR (2002/08), §3・§4.4・表 3]、[Gers IJCNN (2000)]、[Greff TNNLS (2017/10), §III-B]

**全勾配の学習**: Graves と Schmidhuber は、元の LSTM が逆伝播を 1 時刻で打ち切っていた点をやめ、全勾配で学習した。全勾配のほうがわずかに良く、標準の BPTT で学べるので他の RNN と直接比べられ、数値微分で検算できると書く。TIMIT のフレームごとの音素分類で、双方向 LSTM は 69.8%（7 回平均）、双方向 RNN は 69.0%、MLP は 63.1% だった。【査読】[Graves NN (2005/07), §III・§VII・表 I・表 II]

### 2.6 GRU と LSTM との比較

Cho らは、系列を固定長のベクトルへ符号化する RNN と、そこから別の系列を復号する RNN の組（Encoder–Decoder）を出し、その中で新しい隠れユニットを使った。リセットゲートが 0 に近いと前の隠れ状態を無視し、更新ゲートが前の状態をどれだけ持ち越すかを決める。LSTM に動機づけられたが計算と実装はより単純だと書く。原典の本文に「GRU」という語は無く、この名前は Chung らが付けた。【査読】[Cho EMNLP (2014/09), §2.3・脚注 1]、[Chung arXiv (2014/12), §1]

Chung らは LSTM・GRU・tanh の RNN をパラメータ数をそろえて比べた。多声音楽と生の音声で、ゲートを持つ 2 つは tanh を明確に上回ったが、LSTM と GRU の優劣はデータと課題に依存しそうで結論できないとした。両者の共通点として、加算的な更新が複数の時刻を飛び越える近道になり、勾配の消失を和らげると書く。【arXiv】[Chung arXiv (2014/12), §3.3・§5・§6・表 2]

### 2.7 変種の大規模比較

Greff らは、忘却ゲート・peephole・出力の活性化関数を持つ標準の LSTM を基準に、1 点だけ変えた 8 変種を、音声・手書き・音楽の 3 データで、組ごとに 200 試行のランダム探索（計 5,400 回）で比べた。どの変種も基準を有意には改善しなかった。入力と忘却のゲートを結合した形（CIFG）と peephole なしは、性能を大きく落とさずに単純にできた。忘却ゲートと出力の活性化関数が最も重要で、ハイパーパラメータでは学習率がテスト性能の分散の 3 分の 2 超を占めた。【査読】[Greff TNNLS (2017/10), §V-A・§V-B・§VI・図 3・図 5]

Jozefowicz らは進化的な探索で 1 万の構造を評価し、一部の課題で LSTM と GRU を上回る構造（どれも GRU に似る）を見つけたが、全条件で一貫して勝つ構造は無かった。忘却ゲートのバイアスを 1 にした LSTM は GRU との差を詰め、全ての LSTM に勧めると書く。小さい乱数で初期化すると忘却ゲートが約 0.5 になり、1 時刻あたり 0.5 倍の勾配の消失を持ち込むからである。【査読】[Jozefowicz ICML (2015/07), 要旨・§2.2・§4・§5]

### 2.8 そのほかの再帰の型

いずれも要旨だけを確かめた。

- **Layer Normalization**: 1 つの訓練例について層の中の総入力から統計量を取る正規化で、RNN には時刻ごとに計算して使え、隠れ状態の動きの安定に有効だったと書く。【arXiv】[LayerNorm arXiv (2016/07), 要旨]
- **IndRNN**: 同じ層のニューロンを互いに独立にし、再帰の強さを調整して消失・爆発を防ぐ。ReLU でも学べ、5000 step を超える系列と 21 層の網で実験した。【査読】[IndRNN CVPR (2018/03), 要旨]
- **QRNN**: 全時刻を並列に処理する畳み込みと、チャネルごとの簡素な pooling を交互に置き、同じ隠れの大きさの LSTM より最大 16 倍速い。【arXiv】[QRNN arXiv (2016/11), 要旨]
- **SRU**: 並列化しやすい実装と深い網のための初期化を持ち、cuDNN の LSTM より分類と質問応答で 5〜9 倍速い。【査読】[SRU EMNLP (2017/09), 要旨]
- **uRNN**: 再帰行列をユニタリにして固有値の絶対値を 1 に保ち、勾配の消失・爆発を避ける。【査読】[uRNN ICML (2015/11), 要旨]
- **Clockwork RNN**: 隠れ層をモジュールに分け、各モジュールを割り当てた周期でだけ更新する。【査読】[Clockwork ICML (2014/02), 要旨]
- **Echo State Network**: 再帰の部分は固定し、網から出力への重みだけを線形回帰で学ぶ。【arXiv（技術報告）】[ESN TR (2001), §1]

### 2.9 Transformer が問題にした点

Transformer の原典は、再帰モデルが h_t を h_{t-1} と位置 t の入力から作る逐次の性質のため、1 つの訓練例の中で並列化できず、系列が長いとメモリの制約で例をまたいだバッチ化も限られると書く。自己注意は全位置を定数回の逐次演算で結ぶが、再帰層は O(n) 回の逐次演算が要ると比べる。【査読】[Transformer NIPS (2017/06), §1・§4・表 1]

## 3. 線形の再帰と状態空間モデル

### 3.1 系統と何を変えたか

共通するのは次の 3 点で、各論文の要旨で確かめた。学習時は系列方向に並列に計算できる（畳み込みか parallel scan）。推論は再帰で、1 step あたりの計算とメモリが定数になる。後発のものは遷移を入力の関数にした（選択的 SSM、ゲート付きの線形再帰）。本文まで読んだものは位置を書いた。

| 型（arXiv の年月） | 発表先・層 | 何を変えたか | 出典 |
|---|---|---|---|
| Linear Transformer（2020-06） | ICML 2020【査読】 | 自己注意をカーネルの特徴写像の内積に書き換え、O(N²) を O(N) にした。RNN の反復の形で書け、自己回帰の予測が最大 4000 倍速い | [Linear-Transformer ICML (2020/06), 要旨] |
| 線形 RNN の並列化（2017-09） | ICLR 2018【査読】 | 線形の依存だけの RNN は parallel scan で系列方向に学べる。CUDA で最大 9 倍速く、100 万 step 先の依存を学んだ | [Martin-Cundy ICLR (2017/09), 要旨] |
| S4（2021-10） | ICLR 2022【査読】 | 状態行列を低ランク補正つきで安定に対角化し、計算を Cauchy カーネルに帰着。Long Range Arena の全課題で当時の最良、長さ 16k の Path-X も解いた | [S4 ICLR (2021/10), 要旨] |
| DSS・S4D（2022） | NeurIPS 2022【査読】 | 低ランク補正なしの対角の状態行列でも S4 に並ぶ。対角 SSM の初期化を系統立てて調べた | [DSS NeurIPS (2022/03), 要旨]、[S4D NeurIPS (2022/06), 要旨] |
| S5（2022-08） | ICLR 2023【査読】 | 多数の単入力単出力の SSM を 1 つの多入力多出力の SSM にし、parallel scan で計算。Path-X 98.5% | [S5 ICLR (2022/08), 要旨] |
| LRU（2023-03） | ICML 2023【査読】 | 標準の RNN の再帰を線形化・対角化し、パラメータ化と初期化を直し、前向きの計算を正規化して、深い SSM の性能と学習速度に並べた | [LRU ICML (2023/03), 要旨] |
| RWKV（2023-05） | EMNLP 2023【査読】 | 線形注意で、Transformer としても RNN としても書ける形。推論の計算とメモリは定数。14B まで拡大 | [RWKV EMNLP (2023/05), 要旨] |
| RetNet（2023-07） | arXiv | retention で、並列・再帰・chunk ごとの再帰の 3 通りに計算できる | [RetNet arXiv (2023/07), 要旨] |
| Mamba（2023-12） | arXiv（採録は未確認） | SSM のパラメータを入力の関数にした（選択的 SSM）。畳み込みが使えなくなるので、再帰のモードのハードウェア向けの並列アルゴリズムを作った | [Mamba arXiv (2023/12), 要旨] |
| Griffin・Hawk（2024-02） | arXiv | LRU に着想を得たゲート付きの線形再帰（RG-LRU）。Hawk は再帰だけ、Griffin は局所注意と混ぜる | [Griffin arXiv (2024/02), 要旨・冒頭] |
| xLSTM（2024-05） | NeurIPS 2024【査読】 | 指数関数のゲートと正規化・安定化。sLSTM はスカラーのメモリとメモリどうしの混合、mLSTM は行列のメモリで完全に並列化できる | [xLSTM NeurIPS (2024/05), 要旨] |
| Mamba-2（2024-05） | ICML 2024【査読】 | SSM と注意の変種を半分離行列で結ぶ枠組み（SSD）。中核の層を 2〜8 倍速くした | [Mamba-2 ICML (2024/05), 要旨] |
| minLSTM・minGRU（2024-10） | arXiv（採録は未確認） | ゲートから前の隠れ状態への依存と tanh を外し、parallel scan で学べるようにした。T4 で系列長 4096 のとき GRU 比 1324 倍・LSTM 比 1361 倍速いが、メモリは従来の RNN より多い | [minGRU arXiv (2024/10), minGRU・minLSTM の節・図 1] |

### 3.2 online の RL の記憶としての評価

**POPGym（PPO、13 モデル）**: Morad らは 15 環境 × 3 難度で、RLlib の PPO に 13 種の記憶のモデルを載せて比べた（各環境 15M step、各 3 試行、計 1700 試行超）。全環境の MMER の平均は、GRU 0.349 が最良で、IndRNN 0.259、LSTM 0.255、Elman 0.249 と古典の RNN が上位を占め、線形注意の FART 0.138・FWP 0.112 は下位、S4D は −0.180 で最下位だった。S4D は重みの発散でよく落ちたと書く。LRU は比較に入っていない。【査読】[POPGym ICLR (2023/03), §5・§6・図 3]

**S5 をエピソードの境で初期化できる形にした例**: Lu らは S5 の結合演算に reset の印を足し、結合性を保ったまま系列の途中のエピソードの境で隠れ状態を初期化できるようにした。【査読】[S5-ICRL NeurIPS (2023/03), §3.1・付録 A]

- bsuite の memory length（A2C、5 seed）では、S5 は性能と速度の両方で LSTM を大きく上回った。[S5-ICRL NeurIPS (2023/03), §4.1・図 1]
- JAX で再実装した POPGym の Hard の 5 環境（recurrent PPO、8 seed）では、RepeatPreviousHard で S5 0.91、同じ実装の GRU −0.46 だった。Noisy Stateless Pendulum Hard では S5 0.55 が GRU 0.61 を下回った。速度は GRU の 6 倍超（要旨は 5 倍超）と書く。[S5-ICRL NeurIPS (2023/03), §4.2・表 5・図 2b・付録 C]
- 観測と行動をランダムに射影した DMControl のメタ RL（Muesli、軌跡長 1k、3 seed）では、サンプル効率と最終性能の両方で S5 が LSTM を上回った。[S5-ICRL NeurIPS (2023/03), §4.4・図 4・図 5]

**LRU を推す例**: Lu らは正規言語を POMDP に帰着させて Transformer の限界を示し、点ごとの再帰の代表として LRU を推した。PyBullet の観測を隠した 8 課題（TD3、5 seed）では LRU と LSTM が 8 課題すべてで GPT を上回り、両者は全体で同程度だった。PARITY では LSTM が LRU と GPT を大きく上回り、Passive T-Maze の最難は GPT だけが解いた。【査読】[Rethinking-POMDP ICML (2024/05), §4–§6・表 2・付録 D.5]

**そのほかの記憶のモデル**:

- **FFM**: 計算心理学に着想を得た構造の事前知識を入れた記憶で、POPGym の MMER は FFM 0.400 対 GRU 0.349、PPO の 1 エポックは GPU で GRU よりほぼ 2 桁速い。忘却を外すと GRU に負ける。【査読】[FFM NeurIPS (2023/10), 付録 D.2 表 4・図 3・表 3]
- **AGaLiTe**: 線形 Transformer に学習するゲートと特徴写像を足した形で、T-Maze（A2C）では GTrXL と同等、Memory Maze（Async-PPO、1 億 step）では GTrXL に近い成績で計算を 40%、メモリを 50% 減らした。【査読】[AGaLiTe TMLR (2023/10), §1・図 2〜5]
- **Memoroids**: 線形 Transformer・S5・LRU・FFM をモノイドの枠組みで書き直し、系列を短い区切りに切ってバッチにする従来の方法（論文の呼び名は SBB）をやめて tape 型のバッチ（TBB）にした。Double Dueling DQN と POPGym（10 seed）で、ほぼ全ての組でサンプル効率が上がった。FFM では Q 値の約 90% が区切りの外の情報から来ていた。【査読】[Memoroids NeurIPS (2024/02), 図 3・図 4・図 5]
- **SHM**: Visual Match の 250 step と 500 step を SHM だけが完全に解いた（2 位の FFM は 77% と 25%）。比較には S6（Mamba の選択的 SSM）と mLSTM も入るが、その数値は図だけにある。【査読】[SHM ICLR (2024/10), §4.2]

**Mamba を PPO の記憶に載せた比較**: Smirnov と Gu は CleanRL の PPO でネットワークだけを入れ替え、MiniGrid MemoryS11（15M step）で Mamba-2 0.96、GTrXL 0.93、LSTM 0.51、GRU 0.49、Mamba 0.49 を報告した。スループットは Mamba が LSTM の 4.5 倍だった。著者は、Mamba はエピソードの境で状態を初期化せずに学習しており、エピソード間で情報が漏れうると書く。【arXiv】[RLBenchNet arXiv (2025/05), §3.1・表 1・表 3]

**minGRU を online RL に使った例**: PQN で LRU・MinGRU・GRU・FART・MLP を比べた POPGym Arcade は、関係の無い過去へ価値が広がる現象（value smearing）と、記憶を持つことで成績が下がる場合を報告した。本文は要約ツール経由で読み、数値は確かめていない。【arXiv】[POPGym-Arcade arXiv (2025/03), 要旨]

### 3.3 world model とオフラインの RL での評価

**world model**:

- **R2I**: DreamerV3 の world model に S4 系の SSM を入れ、エピソードの境で状態を初期化できるよう S5 の二項演算を作り替えた。POPGym の記憶の課題の一部で当時の最良、Memory Maze で Dreamer と IMPALA を上回った。Atari 100K と DMC では DreamerV3 と同程度で、速度は最大 9 倍。付録は、S4D は畳み込みのモードに頼るため 1 本の系列に複数のエピソードを入れられないと書く。【査読】[R2I ICLR (2024/03), §3・§4.1–4.3・付録 C・付録 S]
- **Drama**: STORM の系列モデルを Mamba-2 にし、Atari100k の 26 ゲーム（各 5 seed）で、world model 7M パラメータで IRIS・TWM と同程度だった。【査読】[Drama ICLR (2024/10), §3.1・表 3]
- **S4WM**: 方策の学習と切り離し、オフラインデータで world model だけを比べた。長期の記憶では Transformer を上回り学習も最速だが、想像のスループットは RNN の RSSM が 10 倍高い。【査読】[S4WM NeurIPS (2023/07), 図 3・Limitations]

**オフラインの行動モデル**:

- **LRAM**: 6 ドメイン 432 課題・8 億 9,400 万遷移の教師あり学習で xLSTM・Mamba・GPT-2 型の DT を比べ、どの規模でも再帰の骨格が Transformer を上回った。206M では xLSTM が Mamba を上回る。推論のスループットも DT よりかなり高い。実機の実験は無い。【査読】[LRAM ICML (2024/10), §4.2・§4.4・図 2b・図 7・Limitations]
- **Decision S4**: 対角 SSM の再帰の見方はオンポリシーで不安定だと示し、対策を出した。数値は確かめていない。【査読】[Decision-S4 ICLR (2023/06), §1・付録 E]
- **Decision Mamba（Ota）**: D4RL では DT を上回る課題があったが、Atari（DQN-replay の 1%、3 seed）の 4 ゲームすべてで Decision ConvFormer を下回った（Breakout 239.2 対 352.7 など）。【arXiv】[Decision-Mamba arXiv (2024/03), 表 1・表 2]
- **DeMa**: 長い系列は計算を増やすだけで性能に効かず、RNN のように使う形ではなく Transformer のように使う形を採った。【査読】[DeMa NeurIPS (2024/05), 要旨・§1]
- **minGRU の RL 実験**: D4RL の 9 データセットの平均で、minLSTM・minGRU は Decision Mamba 以外の全てを上回った。【arXiv】[minGRU arXiv (2024/10), RL の段落・表 3]

## 4. 深層 RL での使い方と比べられ方

### 4.1 DRQN

Hausknecht と Stone は、DQN の最初の全結合層を同じ大きさの LSTM に置き換え、入力を 84×84 の 1 フレームにした。更新の取り出し方として、エピソードを頭から流して隠れ状態を持ち越す形（Bootstrapped Sequential）と、任意の点から unroll の長さだけ流して隠れ状態を毎回 0 から始める形（Bootstrapped Random）を比べ、成績が同程度だったので結果は後者で出した。BPTT は直近 10 step で、比較相手は 10 フレームを積んだ DQN である。【査読（シンポジウム）】[DRQN (2015/07), Stable Recurrent Updates の節・付録 C]

結果は次のとおりである。

- 画面全体を確率 0.5 で隠す Flickering Pong では、DRQN 12.1 対 DQN −9.9 だった。表の DQN が何枚を積んでいたかは確かめていない。[DRQN (2015/07), 付録 C 表 3]
- 通常の Atari 9 ゲームでは、DRQN が上回ったのは Frostbite と Double Dunk、明らかに下回ったのは Beam Rider（3269 対 6923）だった。[DRQN (2015/07), 表 1]
- 通常のゲームで学習してフリッカーのあるゲームで評価すると、DRQN は DQN より成績を多く保った。[DRQN (2015/07), 図 5]
- 4 フレームを積んだうえで LSTM を 10 step unroll する構成は成績を上げなかった。30 unroll × 10 フレームでは 1000 万反復に 56 日以上かかった。[DRQN (2015/07), 付録 A・付録 B]

要旨は、同じ長さの履歴なら再帰はフレームの履歴を積むことの代わりになると書き、学習時の系統的な利点は無いが、観測の質が評価時に変わると適応しやすいと結ぶ。

```
recurrency is a viable alternative to stacking a history of frames

再帰は、フレームの履歴を積むことの実用的な代わりになる
```

[DRQN (2015/07), Abstract]

### 4.2 A3C と IMPALA

A3C の再帰版は、最後の隠れ層のあとに 256 セルの LSTM を足した形である。Atari 57 の human starts で、CPU 4 日の学習の人間正規化の平均は FF 496.8%・LSTM 623.0%、中央値は 116.6%・112.6% だった。57 ゲームでの unroll と隠れ状態の扱いは確かめていない。【査読】[A3C ICML (2016/02), §5.1・表 1]

IMPALA の actor は、n step の軌跡を方策の分布と「軌跡の最初の LSTM 状態」と一緒に learner へ送る。DMLab では LSTM 256 で unroll 100、Atari では feed-forward に 4 フレームを積んで unroll 20 にした。LSTM の有無を比べた結果は本文に見つからなかった。【査読】[IMPALA ICML (2018/02), §3・図 3・付録の表]

### 4.3 R2D2

R2D2 は Ape-X を下敷きに、conv のあとに LSTM 512 を置き、replay に固定長 80 の系列を入れる。隣の系列とは 40 step 重なり、エピソードの境はまたがない。Atari の入力は 4 フレームの stack である。replay は 400 万観測、優先度の指数 0.9、割引率 0.997、burn-in の実験では先頭に 40 step を足す。【査読】[R2D2 ICLR (2019), §2.3・§4・表 2]

隠れ状態の扱いを 3 つ比べた。【査読】[R2D2 ICLR (2019), §3・図 1]

- **zero start state**: 系列の頭で隠れ状態を 0 にする。
- **stored state**: 行動時の隠れ状態を replay に保存し、学習の初期値に使う。古いネットワークが作った状態は今のネットワークの状態とずれうる（論文の語は representational drift と recurrent state staleness）。
- **burn-in**: 系列の前半を unroll だけに使い、残りで損失を取る。

ずれは、保存した真の状態から出した Q と近似の状態から出した Q の差（ΔQ）で測った。DMLab の数レベル（3 seed）で、zero が最も悪く、burn-in だけでは系列の最後のずれがほぼ減らないが成績ははっきり上がり、stored はずれをよく減らした。両方を併せると最後のずれが最小で成績も最も安定したので、本番は stored と burn-in 40 を併用した。著者は、burn-in が 0 から始めた直後の不正確な出力による破壊的な更新を防ぐ、という仮説を置く。actor を 256 から 64 に減らすとパラメータの遅れの平均が約 1500 から約 5500 更新に増え、ΔQ も増えた。【査読】[R2D2 ICLR (2019), §3・図 1・付録]

LSTM を外した版との比較では、Atari-57 の人間正規化の中央値が R2D2 1686.9%（3 seed）、LSTM なし 633.9%、Ape-X 434.1% だった（査読中の版の値）。著者は Atari を 4 フレームを積めばほぼ完全観測とみなしたうえで、LSTM が最高到達点と学習速度の両方に決定的に効いたと書き、RNN を学習させることが表現の学習を助けた可能性を挙げる。評価時に履歴を k step に制限すると、stored で学習した形は全履歴での成績が高いが k を縮めると速く落ち、記憶の要る課題（Watermaze）でだけ zero との差が成績に出た。【査読】[R2D2 ICLR (2019), 表 1・§5・図 4・図 5・結論]

### 4.4 R2D2 の後続

いずれも再帰に関わる点だけを拾った。【査読】

- **NGU**: R2D2 を基盤に、内的報酬を入力として与え、状態・行動・報酬の履歴を再帰の状態で要約する。Atari で frame stack を使わない。系列は長さ 80・重なり 40 で、最初の再帰状態を保存する。LSTM は 512。burn-in の値は確かめていない。[NGU ICLR (2020/02), §2・§4・付録]
- **Agent57**: BPTT の窓を 80 と 160 で比べ、160 は序盤が遅いが安定性が上がり最終点もわずかに高かった（改善が最大なのは Solaris）。エピソードの開始で隠れ状態を 0 にし、直前の外的・内的報酬と行動を入力に含める。[Agent57 ICML (2020/03), §4.3・図 6・付録]
- **MEME**: replay period 80、burn-in 0、trace length 160、積むフレーム数 1、LSTM は 1 層 1024。方策の番号を one-hot で LSTM に入れる形をやめ、方策ごとの Q の Head を並べる形にして、混合方策の間で再帰状態のずれが小さくなると書く。再帰状態は推論サーバの側に持つ。[MEME ICLR (2022/09), §4・付録 A・付録 B.2・付録 B.3]

### 4.5 recurrent PPO

ICLR Blog Track の PPO の実装の解説は、LSTM の実装の要点を 5 つ挙げる。LSTM 層の初期化（重みの std 1、バイアス 0）、状態を 0 で始める、エピソードの終わりで状態を 0 に戻す、minibatch を各環境の連続したデータで組む、rollout の前の状態を保存して学習時に順に作り直す、である。記憶を試すため frame stack を 4 から 1 に減らしている。LSTM と frame stack の比較は図だけで、本文に数値は無い。【blog】[PPO-37 blog (2022/03), LSTM implementation details の節]

CleanRL の文書は、3 seed・既定の 10M step で次の値を出している。下の表は、2 つの版の値を本冊で横に並べたもので、文書はどちらの版も openai/baselines の PPO と比べており、版どうしを比べてはいない。【公式文書】[CleanRL文書 (2026/12), ppo の節（原稿 `docs/rl-algorithms/ppo.md` L197–201・L466–470）]

| ゲーム | ppo_atari_lstm（1 フレーム） | ppo_atari（4 フレームを積む） |
|---|---|---|
| Breakout | 128.92 ± 31.10 | 414.66 ± 28.09 |
| Pong | 19.78 ± 1.58 | 20.36 ± 0.20 |
| BeamRider | 1536.20 ± 612.21 | 1915.93 ± 484.58 |

Stable-Baselines3 の PPO の文書は、再帰の方策の前にまず frame stack を試すよう勧める。frame stack のほうが簡単で速く、たいてい同じくらいの成績が出るという趣旨である。【公式文書】[SB3文書@95a40163 (2026/11), `docs/modules/ppo.md` L31–36]

### 4.6 Recurrent Model-Free RL の知見

Ni・Eysenbach・Salakhutdinov は、設計を詰めた再帰の model-free RL を、遮蔽した連続制御・メタ RL・頑健な RL・汎化・credit assignment の 21 環境で、それぞれの専用手法（VRM、variBAD、MRPO、EPOpt-PPO-FF、IMPALA+SR）と比べ、18 環境で同等以上だと報告した。本文は ar5iv の HTML を要約ツール経由で読み、数値を本文と直接は照合していない。【査読】[Ni ICML (2021/10), §4・§5.2・表 2・表 3・付録 E]

効いた点として次を挙げる。

- actor と critic で RNN の encoder を分けるほうが良い。共有すると勾配のノルムが大きくなり、簡単な POMDP 2 つで学べなかった。[Ni ICML (2021/10), 図 6]
- LSTM と GRU の差は全体には小さい。[Ni ICML (2021/10), 表 2]
- context の長さ（5・64・100 超）の効き方は課題による。Walker-V では 64 から 5 に縮めると良くなった。[Ni ICML (2021/10), 表 3]
- 入力に過去の報酬を足すと、位置だけを観測する課題で効いた。RL の手法の選び方（TD3 か SAC か）も大きく効く。[Ni ICML (2021/10), 表 2・表 3]
- 隠れ状態は context の長さの部分系列を切り出して 0 から始める。seed は 4。[Ni ICML (2021/10), 付録 B・付録 C]

Meng らの LSTM-TD3 は、actor と critic の両方に LSTM を入れ、履歴から記憶を取り出す部分と現在の観測の特徴の部分を分けて統合する。PyBulletGym の POMDP 版（速度の除去・フリッカー・ノイズ・センサーの欠落）で、観測の窓を連結した TD3 はフリッカー版などで失敗し、LSTM-TD3 は 1 つを除いて上回った。履歴長は 5、seed は 4。【査読】[LSTM-TD3 IROS (2021/02), IV 節・VI 節]

### 4.7 Transformer の記憶との比較

**GTrXL**: Parisotto らは Transformer-XL の層正規化の位置を変え、残差の接続を GRU 型のゲートにした。V-MPO で DMLab-30 を 100 億 step 学習し、人間正規化の平均は LSTM（3 層、9.25M）99.3、素の TrXL 5.0、GTrXL（66.4M）117.6 だった。Numpad ではパッドが大きいほど LSTM が悪くなり、2 倍長く学習しても GTrXL に届かなかった。25 組のハイパーパラメータで発散した割合は、LSTM・TrXL・GTrXL が 0%、TrXL-I が 16% だった。読んだのは arXiv v1 である。【査読】[GTrXL ICML (2019/10), 表 1〜3・図 2・図 3]

**記憶と credit assignment の切り分け**: Ni らは GPT-2 型の Transformer と LSTM を、記憶だけを試す課題と credit assignment を試す課題に分けて比べた（10 seed）。Passive T-Maze では Transformer が記憶長 1500 まで解け、LSTM は 250 で崩れた（記憶長 1000 では LSTM の run の約 30% で勾配が NaN）。長期の credit assignment（長さ 250）は両方とも失敗した。PyBullet の短期の記憶の課題では、多くの課題で Transformer のほうがサンプル効率が悪かった。【査読】[Ni NeurIPS (2023/07), 図 3・図 4・図 6・図 8・脚注 8]

**AMAGO**: 長い系列の Transformer を rollout 全体で並列に学ぶ off-policy の in-context RL で、要旨は、従来の再帰型の in-context RL は調整が重く、記憶容量・計画の地平・モデルの大きさがボトルネックだと述べる。要旨だけを読んだ。【査読】[AMAGO ICLR (2023/10), 要旨]

### 4.8 部分観測の比較基盤

**POPGym**: §3.2 の 13 モデルの比較で、frame stack（窓 4）は MMER 0.190 で 7 位だった。GRU・IndRNN・LSTM・Elman より下、線形注意より上である。著者は性能なら GRU、効率なら Elman を勧める。迷路のナビゲーションの課題では MLP が記憶のモデルをほぼ全て上回り、Autoencode と Battleship では 13 モデルがほぼ同じ報酬に収束し、PPO の側の問題の可能性があると書く。Transformer 系で入ったのは線形注意の 2 つだけで、GTrXL などは含まれない。【査読】[POPGym ICLR (2023/03), §5・§6・図 3・図 4]

**Memory Gym**: PPO で GRU と Transformer-XL の agent を比べた（各 5 seed）。有限の課題では TrXL は観測を再構成する補助損失があるときだけ最も効いた。終わりのない 3 課題では GRU が大差で上回った（Endless Mortar Mayhem で GRU は約 115 コマンド、TrXL は平均 17）。GTrXL と LSTM の予備試験は、調整なしでは振るわなかった。【査読】[MemoryGym JMLR (2023/09), 図 6・図 7・付録 D]

**Memory Maze**: DreamerV2、時間方向の打ち切り BPTT を足した DreamerV2、IMPALA を 100M step・5 seed で比べ、9×9 では RL が人間を上回るが 15×15 では大きく下回った。大きい迷路では IMPALA が RL の中で最良で、その LSTM を大きくしても改善しなかった。【査読】[MemoryMaze (2022/10), §5]

### 4.9 frame stack との比べ方の整理

上の出典で frame stack と再帰を比べた箇所を並べる。比べ方が出典ごとに違うので、値どうしは比べられない。

| 出典 | 再帰の側 | frame stack の側 | 結果 |
|---|---|---|---|
| DRQN | 1 フレーム＋LSTM、BPTT 10 | 10 フレームの DQN（履歴の長さをそろえる） | Atari 9 本で系統的な差なし。フリッカーのある Pong では DRQN が上 [DRQN (2015/07), 表 1・表 3] |
| DRQN 付録 | 4 フレーム＋LSTM | （同上） | 上がらなかった [DRQN (2015/07), 付録 A] |
| R2D2 | 4 フレーム＋LSTM | 4 フレームの FF（他は固定） | LSTM が中央値で約 2.7 倍（表の値から本冊で計算）[R2D2 ICLR (2019), 表 1] |
| NGU・MEME | 1 フレーム＋LSTM | 比較なし | frame stack をやめた構成 [NGU ICLR (2020/02), §4]、[MEME ICLR (2022/09), 付録] |
| POPGym | GRU ほか 12 モデル | 窓 4 | frame stack は 13 中 7 位 [POPGym ICLR (2023/03), 図 3] |
| LSTM-TD3 | LSTM、履歴 5 | 観測の窓の連結 | 窓の連結はフリッカー版などで失敗 [LSTM-TD3 IROS (2021/02), VI 節] |
| CleanRL | 1 フレーム＋LSTM | 4 フレーム | 文書は直接比べていない（§4.5） |
| Memory Gym 付録 | （本文の GRU・TrXL） | 4・16 フレーム | Mystery Path は始点と終点が見えれば 16 フレームで解けた [MemoryGym JMLR (2023/09), 付録 C] |

## 5. 実装の要点と公開実装

### 5.1 要点ごとのやり方

**隠れ状態の持ち回り**: どの実装も、並列に動く環境（lane・worker）ごとに隠れ状態を 1 行ずつ持ち、方策の呼び出しで渡して新しい状態を受け取る。CleanRL は全環境の (h, c) を形（層数, 環境数, 128）で 1 組持つ。SB3 contrib は actor 用と critic 用の (h, c) を別々に持つ。SEED RL は learner 側の推論で環境ごとの状態を持ち、MEME は推論サーバ側に持つ。TorchRL は隠れ状態のキーを env の出力に primer として登録し、tensordict に載せて step ごとに運ぶ。【公式コード】[CleanRL@fe8d8a03 (2026/04), `ppo_atari_lstm.py` L228–231・L248]、[SB3-contrib@a8af6368 (2026/10), `ppo_recurrent.py` L161–172]、[SEED-RL@0e1e0ac9 (2022/11), `agents/r2d2/learner.py` L674–679]、[TorchRL@6ffc7a21 (2026/12), `rnn.py` L1146–1220]、【査読】[MEME ICLR (2022/09), 付録]

**エピソードの境での初期化**: 3 つの形がある。

- 各 step で LSTM に入れる前に状態へ (1 − done) を掛ける（CleanRL、SB3 contrib、Sample Factory）。IMPALA と SEED RL は `tf.where(done)` で zero state に置き換え、unroll がエピソードをまたいでよい作りにしている。【公式コード】[CleanRL@fe8d8a03 (2026/04), L148–155]、[SB3-contrib@a8af6368 (2026/10), `policies.py` L195–206]、[scalable_agent@6c0c8a70 (2019/03), `experiment.py` L208–225]、[SEED-RL@0e1e0ac9 (2022/11), `atari/networks.py` L176–218]
- reset の印（TorchRL の is_init、InitTracker が reset のときに真にする）で、印の立った行を 0 にする。【公式コード】[TorchRL@6ffc7a21 (2026/12), `rnn.py` L1392–1400・`_env.py` L1764–1792]
- scan の中で reset の印を見て初期状態に戻す（PureJaxRL・popjaxrl の `jnp.where`）。S5 の RL 版と R2I は、この reset を scan の結合演算そのものに組み込んだ。【公式コード】[PureJaxRL@31756b19 (2024/09), `ppo_rnn.py` L17–43]、【査読】[S5-ICRL NeurIPS (2023/03), §3.1]、[R2I ICLR (2024/03), 付録 C]

done の中身も実装で違う。CleanRL は terminated と truncated の OR を done にして区別しない。SB3 contrib は truncation を info で見分け、終端の観測の V（その環境の critic 用の LSTM 状態で計算）を報酬に足して bootstrap する。【公式コード】[CleanRL@fe8d8a03 (2026/04), L255・L275–283]、[SB3-contrib@a8af6368 (2026/10), `ppo_recurrent.py` L268–285]

**系列の取り出し方**: on-policy と replay で分かれる。

- on-policy で rollout の先頭の状態だけを保存する形: minibatch を環境単位で作り、保存した初期状態から全 step を順に計算し直す（CleanRL は環境の番号を shuffle し、選んだ環境の 128 step を 1 つの minibatch にする）。PureJaxRL も同じである。【公式コード】[CleanRL@fe8d8a03 (2026/04), L234・L296–313]、[PureJaxRL@31756b19 (2024/09), L258–269]
- 境で系列を切って詰める形: SB3 contrib は buffer を環境ごとに時間順に並べ直して連続に切り、minibatch の中でエピソードの開始と環境の切り替わりで系列を切り、最長の系列に合わせて 0 で詰め、mask をかけて損失・advantage の正規化・KL を計算する。各系列の初期状態は、その系列の最初の step で保存した状態である。RLlib は episode を max_seq_len の塊に分けて 0 詰めと mask、Sample Factory は done と rollout の終わりで切って PackedSequence にする。【公式コード】[SB3-contrib@a8af6368 (2026/10), `buffers.py` L17–40・L66–97・L159–243、`ppo_recurrent.py` L342–403]、[RLlib@8a4e3f26 (2026/12), `add_states_from_episodes_to_batch.py` L240–315]、[SampleFactory@cb3e914c (2026/11), `rnn_utils.py` L11–152]
- replay で固定長の系列を取り出す形: R2D2 系は固定長・重なり付きの系列を書き込み、系列の先頭の隠れ状態を一緒に保存する（§4.3）。TorchRL は SliceSampler などで系列を取り出すことを、損失で系列を使うときの大原則としている。【公式文書】[TorchRL@6ffc7a21 (2026/12), `recurrent_state_lifecycle.rst` L16–22]

**BPTT の長さと burn-in**: on-policy の実装は rollout の長さか固定の塊が BPTT の長さになり、burn-in は無い。replay の R2D2 系は burn-in 40 が多い。

**並列の環境と学習の速さ**: IMPALA のコードには、状態の reset のため CuDNN の RNN を使えないというコメントがある。SB3 contrib は、系列の中に境が 1 つも無いときだけ LSTM を一度に呼んで速くする。TorchRL は pad・scan・triton の backend を選べ、"auto" は eager では pad、torch.compile の中では scan になる。【公式コード】[scalable_agent@6c0c8a70 (2019/03), L213–215]、[SB3-contrib@a8af6368 (2026/10), `policies.py` L188–193]、[TorchRL@6ffc7a21 (2026/12), `rnn.py` L975・L1362–1366]

### 5.2 公開実装の比較表

| 実装（見た commit） | 隠れ状態の保存 | 境での初期化 | 系列の取り出し | BPTT の長さ（既定） | burn-in |
|---|---|---|---|---|---|
| CleanRL `ppo_atari_lstm.py`（fe8d8a03） | rollout の先頭の状態だけ | 各 step の前に (1−done)。done は terminated と truncated の OR | 環境単位の minibatch で、全 step を順に計算し直す | rollout 長 128 | なし |
| SB3 contrib RecurrentPPO（a8af6368） | 全 step の入力側の状態（actor・critic 別） | 各 step の前に (1−episode_start)。truncation は V で bootstrap | 連続に切り、境で分けて 0 詰め＋mask | minibatch 内の区間（n_steps 128） | なし |
| Acme R2D2・JAX（1bc05bea） | 系列の先頭の core_state | episode の最初に init。系列は episode をまたがない | 長さ 121（40+80+1）、周期 40、優先度付き、末尾を 0 詰め | trace 80 | 40 |
| SEED RL R2D2（0e1e0ac9） | unroll の先頭の状態 | ネットワークの中で done の時刻に zero state | 長さ 40+100+1、重なり 40、書き込み時に初期優先度 | unroll 100 | 40（stop_gradient あり） |
| TorchRL（6ffc7a21） | step ごとに tensordict に載せる（primer） | is_init（InitTracker） | SliceSampler など（tutorial は 50） | 取り出す長さで決まる | `BurnInTransform` と `Sequence(burn_in=…)` がある |
| RLlib・新 API（8a4e3f26） | episode に STATE_OUT を保存し、max_seq_len ごとに取る | episode の先頭は初期状態 | max_seq_len の塊で 0 詰め＋mask | max_seq_len 20 | 未確認 |
| PureJaxRL・popjaxrl（31756b19・12e5d42b） | rollout の先頭の状態だけ | scan の中で `jnp.where(done)` | 環境単位の permutation | NUM_STEPS 128 | なし |
| Sample Factory（cb3e914c） | step ごとに保存し、系列の先頭から取る | 新しい episode の先頭で 0 を掛ける | done で切って PackedSequence | recurrence＝rollout 32 | 見当たらない |
| IMPALA scalable_agent（6c0c8a70） | unroll の先頭の状態 | 各 step の前に `tf.where(done)` | unroll 単位 | 100 | なし |
| Dopamine（1cba1f9a） | 再帰型の agent なし | ― | ― | ― | ― |

【公式コード】各行の出典は §5.3 に書く。

### 5.3 実装ごとの補足

**CleanRL**: 既定は環境 8、num_steps 128、minibatch 4、更新 4 エポック、frame stack 1、LSTM は 512→128 で直交初期化（gain 1）とバイアス 0。EpisodicLifeEnv を使い、残機が減ると terminated が真になる。文書は「5 つの LSTM の実装の要点」に従うと書く。【公式コード】[CleanRL@fe8d8a03 (2026/04), `ppo_atari_lstm.py` L47–63・L99・L105・L131–136]、【公式文書】[CleanRL文書 (2026/12), 原稿 L443–451]

**SB3 contrib RecurrentPPO**: 既定は n_steps 128、batch 128、10 エポック、LSTM 256 を 1 層、actor と critic で別の LSTM。shuffle は全体をランダムな位置で 2 つに切って入れ替えるだけで、そこから batch_size ずつ連続に切り出す。文書は `predict()` に lstm_states と episode_start を渡すことが特に大事だと注意する。【公式コード】[SB3-contrib@a8af6368 (2026/10), `ppo_recurrent.py` L79–81・`policies.py` L82–86・`buffers.py` L182–199]、【公式文書】[SB3-contrib@a8af6368 (2026/10), `docs/modules/ppo_recurrent.md` L46–80]

**Acme R2D2（JAX 版）**: 既定は burn_in 40、trace 80、sequence_period 40、bootstrap_n 5、batch 64、重要度サンプリングの指数 0.6、優先度の指数 0.9。系列の長さは 121 で、隣の系列とは 81 step 重なる（121 − 40 から本冊で計算）。actor はその step を処理する前の状態を extras の core_state として渡し、系列には先頭の step の core_state だけを残す。学習は保存した状態から始め、先頭の burn_in の観測で online と target の両方を unroll してから、残りで損失を計算する。優先度は系列の |TD| の max と mean を 0.9 と 0.1 で混ぜる。JAX 版の learner には burn-in に stop_gradient を掛ける記述が無く、TF 版は burn-in を `GradientTape` の外で行う。例の `run_r2d2.py` は burn_in 8・trace 40・period 20 に上書きする。【公式コード】[Acme@1bc05bea (2026/11), `agents/jax/r2d2/config.py` L32–53・`builder.py` L53–60・L97–122・`learning.py` L70–157・`agents/tf/r2d2/learning.py` L135–146・`examples/baselines/rl_discrete/run_r2d2.py` L60–72]

**SEED RL R2D2**: 既定は unroll 100、burn_in 40、batch 64、replay 100 unroll、優先度の指数 0.9、n_steps 5、割引率 0.997。unroll が埋まると先頭の状態を付けて queue に入れ、先頭の状態を今の状態に置き換える。書き込む時点で burn-in より後ろの部分から初期優先度を計算する。burn-in した後の状態に `tf.stop_gradient` を掛け、target 側も burn-in する。Atari の frame stack の既定は 4 で、LSTM と併用する。【公式コード】[SEED-RL@0e1e0ac9 (2022/11), `agents/r2d2/learner.py` L47–87・L362–369・L802–827・`atari/r2d2_main.py` L39]

**TorchRL**: `LSTMModule` と `GRUModule` があり、1 step ずつ動くモードでは is_init が真の行の状態を 0 に置き換え、系列を一度に計算するモード（pad の backend）では is_init で軌跡ごとに切り分けて詰め直す。初期状態は系列の最初の step に保存された状態を使う。`BurnInTransform` は replay 用の transform で、no_grad のもとで先頭の burn_in step を通し、残りの系列の先頭に状態を書く。`Sequence` の取り出しは境の扱いを pad・stop・include_reset から選べる。公式文書は、is_init が常に偽だとエラーにならずに境をまたいで状態が持ち越されると注意する。Recurrent DQN の tutorial は LSTM 128、SliceSampler の slice 50、batch 200 で、burn-in と stored state の補正は使っていない。【公式コード】[TorchRL@6ffc7a21 (2026/12), `rnn.py` L801・L1369–1400・L1506–1513・`_env.py` L1924–2073・`sample_units.py` L164–226・`dqn_with_rnn.py` L168–449]、【公式文書】[TorchRL@6ffc7a21 (2026/12), `recurrent_state_lifecycle.rst` L215–224・L316–368]

**Dopamine**: JAX の agent は dqn・full_rainbow・implicit_quantile・ppo・quantile・rainbow・sac、TF の agent は dqn・implicit_quantile・rainbow で、コード検索で "LSTM" は 0 件だった。"recurrent" は、再帰型と通常のアルゴリズムの両方に使える部分系列の replay buffer の docstring に 1 件あるだけである。【公式コード】[Dopamine@1cba1f9a (2026/11), `dopamine/labs/atari_100k/replay_memory/subsequence_replay_buffer.py` L15]

## 6. 批判と懸念

### 6.1 RNN 一般への批判

- **長い依存は勾配法では原理的に学びにくい**: 雑音に強く保持すると過去への勾配が消え、保持と学習の効率はトレードオフになる。【査読】[Bengio TNN (1994/03), §4・§6]
- **LSTM の原典が自ら挙げた限界**: 打ち切った勾配では、遠い 2 入力の XOR のように途中まで解いても誤差が減らない課題を解きにくい。500 step のパリティのように、ランダムな重みの推測ならすぐ解ける課題が解けない。99 step 前と 100 step 前の区別のような正確な数え上げは、勾配法全般で実際上できない。【査読】[LSTM NC (1997/11), §6.1]
- **初期化の落とし穴**: 忘却ゲートのバイアスを小さい乱数で始めると 0.5 倍の勾配の消失が入り、LSTM は長い依存を学べないと誤って結論しかねない。【査読】[Jozefowicz ICML (2015/07), §2.2]
- **変種の差は小さい**: LSTM の 8 変種はどれも基準を有意に改善せず、1 万構造の探索でも LSTM と GRU に一貫して勝つ構造は無く、LSTM と GRU の優劣も結論できなかった。【査読】[Greff TNNLS (2017/10), §V-A]、[Jozefowicz ICML (2015/07), §5]、【arXiv】[Chung arXiv (2014/12), §5]
- **逐次の計算で並列化できない**: 1 つの訓練例の中で並列化できず、逐次演算と経路長が O(n) になる。【査読】[Transformer NIPS (2017/06), §1・§4]、【arXiv】[QRNN arXiv (2016/11), 要旨]

### 6.2 線形の再帰と SSM への批判

- **文脈からのコピーと想起が苦手**: 固定の大きさの状態を持つモデルは、文脈の中の文字列のコピーで状態の大きさに制限され、事前学習済みの Mamba は文脈の「電話帳」から番号を引く課題で同じ規模の Transformer（Pythia）に大きく劣った。ゲート付き畳み込み系と注意の perplexity の差の 82% は、文脈から以前の内容を思い出す力（associative recall）で説明できる。【査読】[Repeat-After-Me ICML (2024/02), 要旨・事前学習モデルの節]、【arXiv】[Zoology arXiv (2023/12), 要旨]
- **状態の追跡ができない**: SSM の表現力は Transformer と同じ TC⁰ に収まり、置換の合成のような状態の追跡が解けない。Mamba 型の SSM は実験でも苦戦した。【査読】[Illusion-of-State ICML (2024/04), 要旨]
- **事前学習済みの Hawk・Griffin**: 追加の学習なしでは、コピーと厳密な検索で Transformer に劣る。【arXiv】[Griffin arXiv (2024/02), §6.2]
- **RL での不安定と不利**: POPGym で S4D は最下位で重みの発散でよく落ち、線形注意も下位だった。教師あり学習での順位は RL の代理にならないと結論する。【査読】[POPGym ICLR (2023/03), §6]
- **エピソードの境を扱えない形がある**: S4D は畳み込みのモードに頼るため、1 本の系列に複数のエピソードを入れられない。PPO の比較で Mamba を境で初期化せずに学習した例もある。【査読】[R2I ICLR (2024/03), 付録 S]、【arXiv】[RLBenchNet arXiv (2025/05), §3.1]
- **課題によって古典の RNN が勝つ**: PARITY と EVEN PAIRS では LSTM が LRU を上回り、Noisy Stateless Pendulum Hard では GRU が S5 を上回った。【査読】[Rethinking-POMDP ICML (2024/05), 付録 D.5]、[S5-ICRL NeurIPS (2023/03), 表 5]
- **オフラインでの不利**: Decision Mamba は Atari の 4 ゲームすべてで Decision ConvFormer を下回った。DeMa は長い系列を入れても性能が上がらなかった。【arXiv】[Decision-Mamba arXiv (2024/03), 表 2]、【査読】[DeMa NeurIPS (2024/05), 要旨]

### 6.3 深層 RL の記憶への懸念と効かなかった報告

- **frame stack に対して系統的な利点が無い**: DRQN は、フリッカーのある 10 環境でも通常の Atari でも系統的な改善は無いと結論し、Beam Rider ではっきり悪化した。【査読（シンポジウム）】[DRQN (2015/07), Discussion・表 1]
- **計算が重い**: DRQN は 30 unroll × 10 フレームで 1000 万反復に 56 日以上かかった。SB3 contrib の issue では、LSTM 版が 104 fps、MLP の PPO が約 1000 fps という報告に、メンテナが想定どおりだと答えた。CleanRL の PPO＋LSTM は Python の for ループのせいで遅いとメンテナが書く。【査読（シンポジウム）】[DRQN (2015/07), 付録 B]、【issue】[SB3-contrib issue #113 (2022/10)]、[CleanRL issue #276 (2022/09)]
- **zero start state の害と隠れ状態の古さ**: 系列の頭で Q の見積もりが狂い、burn-in が無いと破壊的な更新になる。actor が少ないほどパラメータの遅れと ΔQ が増える。【査読】[R2D2 ICLR (2019), §3・付録]
- **actor と critic の encoder の共有**: 共有すると勾配のノルムが増えて学習に失敗した。off-policy の再帰は Ant-Dir・Humanoid-Dir・Walker-V で on-policy の手法に負けた。【査読】[Ni ICML (2021/10), 図 6・§5]
- **勾配の不安定**: 記憶長 1000 の T-Maze で LSTM の run の約 30% が NaN の勾配を出した。【査読】[Ni NeurIPS (2023/07), 脚注 8]
- **記憶を持つことで下がる場合**: POPGym の迷路では MLP が最良で、POPGym Arcade は記憶による成績の低下と value smearing を報告する。【査読】[POPGym ICLR (2023/03), §6]、【arXiv】[POPGym-Arcade arXiv (2025/03), 要旨]
- **Transformer の記憶も万能ではない**: 長期の credit assignment は改善せず、短期の課題ではサンプル効率が LSTM に劣った。素の TrXL は学習できず、終わりのない課題では TrXL が GRU に大差で負けた。【査読】[Ni NeurIPS (2023/07), 図 6〜8]、[GTrXL ICML (2019/10), 表 1]、[MemoryGym JMLR (2023/09), 図 7]

### 6.4 公開実装の既知の問題

- **境の扱いの誤り**: TorchRL では、ParallelEnv で隠れ状態が毎 step 0 になる報告（#1406）と、詰めた batch の中で短い軌跡の隠れ状態が誤って 0 になる報告（#3711）があり、どちらも閉じられている。公式文書は is_init が常に偽でもエラーにならないと注意する。【issue】[TorchRL issue #1406 (2023/09)]、[TorchRL issue #3711 (2026/05)]、【公式文書】[TorchRL@6ffc7a21 (2026/12), `recurrent_state_lifecycle.rst` L215–224]
- **再帰の critic と GAE**: TorchRL で再帰型の critic の GAE が vmap で失敗する報告があり、PR #2376 で直された。【issue】[TorchRL issue #2372 (2024/08)]
- **rollout の先頭の状態**: CleanRL で、rollout の先頭の状態が 0 でない理由を問う issue に、メンテナは rollout は軌跡の断片なので reset は done で行うと答えた。【issue】[CleanRL issue #506 (2025/03)]
- **並列数で学習が悪くなる報告**: SB3 contrib で、32 環境にすると 1 環境より学習が悪くなったという報告がある（コメントなし）。【issue】[SB3-contrib issue #210 (2023/10)]
- **実装の未対応**: Acme は episode の終わりの短い部分系列を全て 0 詰めで書き込むことが TODO のまま。SEED RL は abandoned で終わった episode を R2D2 で扱えず assert で止まる。【公式コード】[Acme@1bc05bea (2026/11), `builder.py` L48–50]、[SEED-RL@0e1e0ac9 (2022/11), `learner.py` L749–751]

## 7. 総合評価

- 論点 (1) は、原典の本文で一続きの流れが確かめられた。勾配の消失の解析 → LSTM の CEC とゲート → 忘却ゲート・peephole・全勾配 → GRU の簡素化 → 大規模比較で標準の LSTM が残る、という順である。弱点として残った逐次の計算は、Transformer と線形の再帰の両方の出発点になった。
- 論点 (2) は、系統としての変化（学習時の並列、推論時の定数メモリ、入力に依存する遷移）は要旨で一致して確かめられた。RL での評価は、2023 年の大規模比較では不利、境で初期化できる scan を作った後の個別の論文では有利、という形で割れている。有利な報告の多くは提案者自身の比較で、比較相手の調整や実装（JAX への置き換えなど）が揃っていない。この報告での読み取り（推論）として、「エピソードの境での初期化を scan に組み込めるか」が、SSM を online の RL に使えるかどうかを分けた点として、複数の論文（S5 の RL 版、R2I、RLBenchNet の注記）に共通して現れる。
- 論点 (3) は、再帰が効くかどうかが課題の部分観測の強さで分かれる。ほぼ完全観測の Atari（4 フレームを積む）では、DRQN は利点なしとし、R2D2 は大きな差を報告した。両者は学習器・予算・系列の扱いが違う（DRQN は BPTT 10・zero start、R2D2 は 80 step・stored state・burn-in・分散学習）ので、この違いを再帰の有無だけに帰すことはできない。記憶が要る課題では、GRU・LSTM が Transformer や SSM に対して今も強い基準として残っている（POPGym、Memory Gym、Ni ら 2022）。
- 論点 (4) は、公開実装の作りが on-policy と replay で大きく分かれ、どちらも「環境ごとの状態」「境の印での初期化」「系列の先頭の状態の保存」の 3 点は共通している。違いは、境で系列を切って詰めるか（SB3 contrib・RLlib）、切らずにネットワークの中で reset するか（CleanRL・SEED RL・IMPALA）、burn-in を置くか（R2D2 系だけ）、truncation を区別するか（SB3 contrib は区別、CleanRL はしない）である。

## 8. 調査の限界

- **R2D2 の最終版**: OpenReview が自動取得を拒んだため、査読中の版（匿名）の数値だけを確かめた。NGU の論文は R2D2 の Atari の中央値を 1920.6% と引いており、最終版の値は §4.3 と違う可能性がある。被引用数も S2 で取れず、OA の値を使った。
- **要約ツール経由・要旨だけのもの**: Ni ら 2022 の数値（ar5iv の HTML を要約ツールで読んだ）、AMAGO、POPGym Arcade、§2.8 と §3.1 の多くの論文（要旨だけ）。§3.1 の S4・LRU・Mamba・RWKV・RetNet・xLSTM の本文の表には当たっていない。
- **原典の本文が読めなかったもの**: 忘却ゲートの Gers ら（2000）、peephole の初出の IJCNN 2000 の論文、Williams と Peng（1990）。いずれも要旨と後続論文の記述による。
- **確かめていない値**: DRQN の seed の数と Flickering の表の DQN の積む枚数、A3C の LSTM 版の unroll、NGU と Agent57 の burn-in、POPGym の BPTT の打ち切り長、Memory Maze の表 3 の数値、R2I・DeMa の seed の数、Decision S4 の数値、CleanRL と blog の LSTM 版の学習 step 数（文書の benchmark の指定から既定の 10M と読んだ）、SHM の S6・mLSTM の値（図だけ）。
- **発表先の未確認**: Mamba・minGRU・Zoology の採録、RWKV が EMNLP の本会か Findings か、Chung ら 2014 のワークショップでの発表、QRNN の採録、xLSTM・DSS・S4D・POPGym の所属。
- **被引用数**: S2 の API は多くの試行で 429 を返し、§2 の論文は OA だけ、influential は §3・§4 の一部だけである。Hochreiter 1991、Jordan 1986 の技術報告、Gers 2002、Jaeger 2001、Blelloch 1990、uRNN（OA の記録の題が合わない）は未取得。OA の値は arXiv 版と会議版が分かれるかどうかで大きく変わる。
- **公開実装**: 何も実行していない。SB3 と CleanRL の W&B の report（frame stack と LSTM の比較）は開いていない。Acme の初期優先度と JAX 版の burn-in で実際に勾配が流れるか、TorchRL の再帰での terminated と truncated の扱い、RLlib の旧 API と burn-in、Sample Factory の actor 側の状態の保存は確かめていない。Dopamine は既定のブランチの tree とコード検索だけを見た。
- **探したが読んでいないもの**: Huang らと Lv らの Decision Mamba（NeurIPS 2024）、Hieros（ICML 2024）、Based。minGRU を online の PPO・DQN 系に使った比較は POPGym Arcade 以外に見つからなかった。

## 9. 出典の一覧

被引用数は 2026-12-02 の取得。S2 は Semantic Scholar（括弧内は influential）、OA は OpenAlex、CR は Crossref。

### 歴代の RNN

[Jordan TR, 1986/05] Michael I. Jordan（Institute for Cognitive Science, UC San Diego）. "Serial Order: A Parallel Distributed Processing Approach." ICS Report 8604（1997 年に書籍の章として再録、DOI 10.1016/S0166-4115(97)80111-2）. 被引用: 1986 年版は未取得、1997 年版 OA 994. https://www.osti.gov/biblio/6910294

[Elman CogSci, 1990/03] Jeffrey L. Elman（University of California, San Diego）. "Finding Structure in Time." Cognitive Science 14(2):179–211. 被引用: OA 14,785、CR 10,566. https://doi.org/10.1207/s15516709cog1402_1

[Werbos ProcIEEE, 1990/10] Paul J. Werbos（National Science Foundation）. "Backpropagation Through Time: What It Does and How to Do It." Proceedings of the IEEE 78(10):1550–1560. 被引用: OA 6,343. https://doi.org/10.1109/5.58337

[Williams-Peng NC, 1990/12] Ronald J. Williams, Jing Peng（所属は未確認）. "An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories." Neural Computation 2(4):490–501. 被引用: OA 788、CR 437. https://doi.org/10.1162/neco.1990.2.4.490

[Hochreiter 修論, 1991/06] Sepp Hochreiter（TU München、指導 Jürgen Schmidhuber）. "Untersuchungen zu dynamischen neuronalen Netzen." Diplomarbeit（ドイツ語）. 被引用: 未取得. https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf

[Bengio TNN, 1994/03] Yoshua Bengio, Patrice Simard（AT&T Bell Laboratories）, Paolo Frasconi（Università di Firenze）. "Learning Long-Term Dependencies with Gradient Descent is Difficult." IEEE Transactions on Neural Networks 5(2):157–166（読んだのはプレプリント）. 被引用: OA 11,625、CR 7,226. https://doi.org/10.1109/72.279181

[LSTM NC, 1997/11] Sepp Hochreiter（TU München）, Jürgen Schmidhuber（IDSIA）. "Long Short-Term Memory." Neural Computation 9(8):1735–1780. 被引用: OA 136,420. https://doi.org/10.1162/neco.1997.9.8.1735

[Gers NC, 2000/10] Felix A. Gers, Jürgen Schmidhuber, Fred Cummins（IDSIA）. "Learning to Forget: Continual Prediction with LSTM." Neural Computation 12(10):2451–2471（本文は読めず、要旨による）. 被引用: OA 7,075. https://doi.org/10.1162/089976600300015015

[Gers IJCNN, 2000] Felix A. Gers, Jürgen Schmidhuber（IDSIA）. "Recurrent Nets that Time and Count." IJCNN 2000, vol.3, pp.189–194（本文は未確認）. 被引用: OA 890、CR 426. https://doi.org/10.1109/IJCNN.2000.861302

[Gers JMLR, 2002/08] Felix A. Gers, Nicol N. Schraudolph, Jürgen Schmidhuber（IDSIA、ETH Zürich）. "Learning Precise Timing with LSTM Recurrent Networks." JMLR 3:115–143. 被引用: 未取得. https://www.jmlr.org/papers/volume3/gers02a/gers02a.pdf

[Graves NN, 2005/07] Alex Graves, Jürgen Schmidhuber（IDSIA、TU Munich）. "Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network Architectures." Neural Networks 18(5–6):602–610. 被引用: OA 7,260、CR 5,033. https://doi.org/10.1016/j.neunet.2005.06.042

[Pascanu ICML, 2013/02] Razvan Pascanu, Tomas Mikolov, Yoshua Bengio（Université de Montréal、Brno University of Technology）. "On the Difficulty of Training Recurrent Neural Networks." ICML 2013, PMLR 28(3):1310–1318（読んだのは arXiv v2）. 被引用: OA 6,111. https://proceedings.mlr.press/v28/pascanu13.html

[Clockwork ICML, 2014/02] Jan Koutník, Klaus Greff, Faustino Gomez, Jürgen Schmidhuber（IDSIA）. "A Clockwork RNN." ICML 2014, PMLR 32(2):1863–1871. 被引用: OA 400. https://arxiv.org/abs/1402.3511

[Cho EMNLP, 2014/09] Kyunghyun Cho ほか（Université de Montréal、Jacobs University、Université du Maine）. "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation." EMNLP 2014（読んだのは arXiv v3）. 被引用: OA 27,821（EMNLP 版）・11,571（arXiv 版）. https://arxiv.org/abs/1406.1078

[Chung arXiv, 2014/12] Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio（Université de Montréal）. "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling." arXiv（発表先は未確認）. 被引用: OA 20,050. https://arxiv.org/abs/1412.3555

[Jozefowicz ICML, 2015/07] Rafal Jozefowicz, Wojciech Zaremba, Ilya Sutskever（Google、NYU・Facebook）. "An Empirical Exploration of Recurrent Network Architectures." ICML 2015, JMLR W&CP 37. 被引用: OA 2,067. https://proceedings.mlr.press/v37/jozefowicz15.pdf

[uRNN ICML, 2015/11] Martin Arjovsky, Amar Shah, Yoshua Bengio. "Unitary Evolution Recurrent Neural Networks." ICML 2016, PMLR 48:1120–1128. 被引用: 未取得（OA の記録の題が合わない）. https://arxiv.org/abs/1511.06464

[LayerNorm arXiv, 2016/07] Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton. "Layer Normalization." arXiv. 被引用: OA 15,164. https://arxiv.org/abs/1607.06450

[QRNN arXiv, 2016/11] James Bradbury, Stephen Merity, Caiming Xiong, Richard Socher. "Quasi-Recurrent Neural Networks." arXiv（ICLR 2017 に投稿、採録は未確認）. 被引用: OA 509. https://arxiv.org/abs/1611.01576

[SRU EMNLP, 2017/09] Tao Lei, Yu Zhang, Sida I. Wang, Hui Dai, Yoav Artzi. "Simple Recurrent Units for Highly Parallelizable Recurrence." EMNLP 2018. 被引用: OA 466（EMNLP 版）. https://arxiv.org/abs/1709.02755

[Transformer NIPS, 2017/06] Ashish Vaswani ほか（Google Brain、Google Research、University of Toronto）. "Attention Is All You Need." NIPS 2017. 被引用: OA 129,061. https://arxiv.org/abs/1706.03762

[Greff TNNLS, 2017/10] Klaus Greff, Rupesh K. Srivastava, Jan Koutník, Bas R. Steunebrink, Jürgen Schmidhuber（IDSIA・SUPSI・USI）. "LSTM: A Search Space Odyssey." IEEE TNNLS 28(10):2222–2232（読んだのは arXiv v2）. 被引用: OA 8,449、CR 5,813. https://arxiv.org/abs/1503.04069

[IndRNN CVPR, 2018/03] Shuai Li, Wanqing Li, Chris Cook, Ce Zhu, Yanbo Gao. "Independently Recurrent Neural Network (IndRNN): Building A Longer and Deeper RNN." CVPR 2018. 被引用: OA 1,191. https://arxiv.org/abs/1803.04831

[ESN TR, 2001] Herbert Jaeger（German National Research Center for Information Technology）. "The 'Echo State' Approach to Analysing and Training Recurrent Neural Networks." GMD Report 148（読んだのは 2010 年の訂正版）. 被引用: 未取得. https://www.ai.rug.nl/minds/uploads/EchoStatesTechRep.pdf

### 線形の再帰と SSM

[Martin-Cundy ICLR, 2017/09] Eric Martin, Chris Cundy（UC Berkeley、Oxford）. "Parallelizing Linear Recurrent Neural Nets Over Sequence Length." ICLR 2018. 被引用: S2 206 (16)、OA 169. https://arxiv.org/abs/1709.04057

[Linear-Transformer ICML, 2020/06] Angelos Katharopoulos ほか（Idiap、EPFL、University of Washington）. "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention." ICML 2020. 被引用: S2 3,545 (369)、OA 3,880. https://arxiv.org/abs/2006.16236

[S4 ICLR, 2021/10] Albert Gu, Karan Goel, Christopher Ré（Stanford）. "Efficiently Modeling Long Sequences with Structured State Spaces." ICLR 2022. 被引用: S2 4,870 (399)、OA 5,163. https://arxiv.org/abs/2111.00396

[DSS NeurIPS, 2022/03] Ankit Gupta ほか（所属は未確認）. "Diagonal State Spaces are as Effective as Structured State Spaces." NeurIPS 2022. 被引用: S2 577 (42). https://arxiv.org/abs/2203.14343

[S4D NeurIPS, 2022/06] Albert Gu ほか（所属は未確認）. "On the Parameterization and Initialization of Diagonal State Space Models." NeurIPS 2022. 被引用: S2 737 (87). https://arxiv.org/abs/2206.11893

[S5 ICLR, 2022/08] Jimmy T. H. Smith, Andrew Warrington, Scott W. Linderman（Stanford）. "Simplified State Space Layers for Sequence Modeling." ICLR 2023. 被引用: S2 1,258 (83)、OA 1,389. https://arxiv.org/abs/2208.04933

[LRU ICML, 2023/03] Antonio Orvieto ほか（ETH Zurich、DeepMind）. "Resurrecting Recurrent Neural Networks for Long Sequences." ICML 2023. 被引用: S2 617 (92)、OA 627. https://arxiv.org/abs/2303.06349

[RWKV EMNLP, 2023/05] Bo Peng ほか（多機関）. "RWKV: Reinventing RNNs for the Transformer Era." EMNLP 2023（本会か Findings かは未確認）. 被引用: S2 1,332 (98)、OA 864. https://arxiv.org/abs/2305.13048

[RetNet arXiv, 2023/07] Yutao Sun ほか（Microsoft Research、Tsinghua University）. "Retentive Network: A Successor to Transformer for Large Language Models." arXiv. 被引用: S2 866 (91)、OA 1,173. https://arxiv.org/abs/2307.08621

[Mamba arXiv, 2023/12] Albert Gu, Tri Dao（Carnegie Mellon University、Princeton University）. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv（採録は未確認）. 被引用: S2 10,657 (1,473)、OA 13,618. https://arxiv.org/abs/2312.00752

[Griffin arXiv, 2024/02] Soham De, Samuel L. Smith ほか（Google DeepMind）. "Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models." arXiv. 被引用: S2 309 (26)、OA 389. https://arxiv.org/abs/2402.19427

[xLSTM NeurIPS, 2024/05] Maximilian Beck ほか（所属は未確認）. "xLSTM: Extended Long Short-Term Memory." NeurIPS 2024. 被引用: S2 769 (64)、OA 1,275. https://arxiv.org/abs/2405.04517

[Mamba-2 ICML, 2024/05] Tri Dao, Albert Gu（Princeton University、Carnegie Mellon University）. "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality." ICML 2024. 被引用: S2 2,349 (376)、OA 2,454. https://arxiv.org/abs/2405.21060

[minGRU arXiv, 2024/10] Leo Feng ほか（Mila、Borealis AI）. "Were RNNs All We Needed?" arXiv（採録は未確認）. 被引用: S2 85 (9)、OA 136. https://arxiv.org/abs/2410.01201

[Zoology arXiv, 2023/12] Simran Arora ほか. "Zoology: Measuring and Improving Recall in Efficient Language Models." arXiv（採録は未確認）. 被引用: S2 259 (39). https://arxiv.org/abs/2312.04927

[Repeat-After-Me ICML, 2024/02] Samy Jelassi, David Brandfonbrener, Sham M. Kakade, Eran Malach（Harvard University）. "Repeat After Me: Transformers are Better than State Space Models at Copying." ICML 2024. 被引用: S2 279 (31). https://arxiv.org/abs/2402.01032

[Illusion-of-State ICML, 2024/04] William Merrill, Jackson Petty, Ashish Sabharwal. "The Illusion of State in State-Space Models." ICML 2024. 被引用: S2 235 (39). https://arxiv.org/abs/2404.08819

### 線形の再帰と SSM の RL での評価

[POPGym ICLR, 2023/03] Steven Morad, Ryan Kortvelesy, Matteo Bettini, Stephan Liwicki, Amanda Prorok（所属は未確認）. "POPGym: Benchmarking Partially Observable Reinforcement Learning." ICLR 2023. 被引用: S2 84 (13). https://arxiv.org/abs/2303.01859

[S5-ICRL NeurIPS, 2023/03] Chris Lu, Yannick Schroecker, Albert Gu, Emilio Parisotto, Jakob Foerster, Satinder Singh, Feryal Behbahani（FLAIR・University of Oxford、DeepMind）. "Structured State Space Models for In-Context Reinforcement Learning." NeurIPS 2023. 被引用: S2 174 (9). https://arxiv.org/abs/2303.03982

[S4WM NeurIPS, 2023/07] Fei Deng, Junyeong Park, Sungjin Ahn（Rutgers University、KAIST）. "Facing Off World Model Backbones: RNNs, Transformers, and S4." NeurIPS 2023（S2 の venue 欄）. 被引用: S2 56 (1). https://arxiv.org/abs/2307.02064

[FFM NeurIPS, 2023/10] Steven Morad ほか（University of Cambridge、Toshiba Europe）. "Reinforcement Learning with Fast and Forgetful Memory." NeurIPS 2023（S2 の venue 欄）. 被引用: S2 13 (2). https://arxiv.org/abs/2310.04128

[AGaLiTe TMLR, 2023/10] Subhojeet Pramanik, Esraa Elelimy, Marlos C. Machado, Adam White（University of Alberta、Amii、CIFAR）. "AGaLiTe: Approximate Gated Linear Transformers for Online Reinforcement Learning."（旧題 "Recurrent Linear Transformers"）TMLR 2024-10. 被引用: S2 11 (0). https://arxiv.org/abs/2310.15719

[Decision-S4 ICLR, 2023/06] Shmuel Bar-David, Itamar Zimerman, Eliya Nachmani, Lior Wolf（所属は未確認）. "Decision S4: Efficient Sequence-Based RL via State Spaces Layers." ICLR 2023. 被引用: S2 38 (0). https://arxiv.org/abs/2306.05167

[Memoroids NeurIPS, 2024/02] Steven Morad, Chris Lu, Ryan Kortvelesy, Stephan Liwicki, Jakob Foerster, Amanda Prorok（University of Macau、Cambridge、Oxford、Toshiba Europe）. "Recurrent Reinforcement Learning with Memoroids." NeurIPS 2024. 被引用: S2 9 (1). https://arxiv.org/abs/2402.09900

[R2I ICLR, 2024/03] Mohammad Reza Samsami ほか（Mila、Université de Montréal、Polytechnique Montréal、CIFAR）. "Mastering Memory Tasks with World Models." ICLR 2024. 被引用: S2 55 (3). https://arxiv.org/abs/2403.04253

[Decision-Mamba arXiv, 2024/03] Toshihiro Ota（CyberAgent AI Lab、RIKEN iTHEMS）. "Decision Mamba: Reinforcement Learning via Sequence Modeling with Selective State Spaces." arXiv. 被引用: S2 40 (6). https://arxiv.org/abs/2403.19925

[DeMa NeurIPS, 2024/05] Yang Dai ほか（National University of Defense Technology、Zhejiang University ほか）. "Is Mamba Compatible with Trajectory Optimization in Offline Reinforcement Learning?" NeurIPS 2024. 被引用: S2 11 (0). https://arxiv.org/abs/2405.12094

[Rethinking-POMDP ICML, 2024/05] Chenhao Lu, Ruizhe Shi, Yuyao Liu, Kaizhe Hu, Simon S. Du, Huazhe Xu（Tsinghua IIIS、University of Washington、Shanghai Qi Zhi Institute、Shanghai AI Lab）. "Rethinking Transformers in Solving POMDPs." ICML 2024. 被引用: S2 13 (1). https://arxiv.org/abs/2405.17358

[Drama ICLR, 2024/10] Wenlong Wang ほか（Trinity College Dublin）. "Drama: Mamba-Enabled Model-Based Reinforcement Learning Is Sample and Parameter Efficient." ICLR 2025. 被引用: S2 10 (1). https://arxiv.org/abs/2410.08893

[LRAM ICML, 2024/10] Thomas Schmied ほか（JKU Linz、NXAI GmbH、Google DeepMind、Mila）. "A Large Recurrent Action Model: xLSTM enables Fast Inference for Robotics Tasks." ICML 2025. 被引用: S2 19 (2). https://arxiv.org/abs/2410.22391

[SHM ICLR, 2024/10] Hung Le ほか（Deakin University）. "Stable Hadamard Memory: Revitalizing Memory-Augmented Agents for Reinforcement Learning." ICLR 2025（S2 の venue 欄）. 被引用: S2 13 (1). https://arxiv.org/abs/2410.10132

[POPGym-Arcade arXiv, 2025/03] Zekang Wang, Zhe He, Borong Zhang, Edan Toledo, Steven Morad（University of Macau、UCL）. "Investigating Memory in (Model-Free) RL with POPGym Arcade." arXiv（v6 は 2025-10）. 被引用: S2 2 (0). https://arxiv.org/abs/2503.01450

[RLBenchNet arXiv, 2025/05] Ivan Smirnov, Shangding Gu（Deggendorf Institute of Technology、TU Munich）. "RLBenchNet: The Right Network for the Right Reinforcement Learning Task." arXiv. 被引用: S2 4 (1). https://arxiv.org/abs/2505.15040

### 深層 RL での再帰

[DRQN, 2015/07] Matthew Hausknecht, Peter Stone（The University of Texas at Austin）. "Deep Recurrent Q-Learning for Partially Observable MDPs." AAAI Fall Symposium 2015（読んだのは arXiv v4、2017-01）. 被引用: S2 2,093 (187). https://arxiv.org/abs/1507.06527

[A3C ICML, 2016/02] Volodymyr Mnih ほか（Google DeepMind、MILA）. "Asynchronous Methods for Deep Reinforcement Learning." ICML 2016. 被引用: S2 10,763 (1,386). https://arxiv.org/abs/1602.01783

[IMPALA ICML, 2018/02] Lasse Espeholt ほか（DeepMind）. "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures." ICML 2018. 被引用: S2 2,019 (275). https://arxiv.org/abs/1802.01561

[R2D2 ICLR, 2019] Steven Kapturowski, Georg Ostrovski, John Quan, Rémi Munos, Will Dabney（DeepMind。著者名は ICLR の頁で確認、読んだ版は匿名）. "Recurrent Experience Replay in Distributed Reinforcement Learning." ICLR 2019（読んだのは査読中の版）. 被引用: OA 664. https://openreview.net/forum?id=r1lyTjAqYX

[GTrXL ICML, 2019/10] Emilio Parisotto ほか（DeepMind）. "Stabilizing Transformers for Reinforcement Learning." ICML 2020（読んだのは arXiv v1）. 被引用: S2 547 (50). https://arxiv.org/abs/1910.06764

[NGU ICLR, 2020/02] Adrià Puigdomènech Badia ほか（DeepMind）. "Never Give Up: Learning Directed Exploration Strategies." ICLR 2020. 被引用: S2 381 (52). https://arxiv.org/abs/2002.06038

[Agent57 ICML, 2020/03] Adrià Puigdomènech Badia, Bilal Piot, Steven Kapturowski, Pablo Sprechmann ほか（DeepMind）. "Agent57: Outperforming the Atari Human Benchmark." ICML 2020. 被引用: S2 615 (46). https://arxiv.org/abs/2003.13350

[LSTM-TD3 IROS, 2021/02] Lingheng Meng, Rob Gorbet, Dana Kulić. "Memory-based Deep Reinforcement Learning for POMDPs." IROS 2021. 被引用: S2 148 (10). https://arxiv.org/abs/2102.12344

[Ni ICML, 2021/10] Tianwei Ni, Benjamin Eysenbach, Ruslan Salakhutdinov（Carnegie Mellon University、Mila）. "Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs." ICML 2022. 被引用: S2 216 (26). https://arxiv.org/abs/2110.05038

[MEME ICLR, 2022/09] Steven Kapturowski, Víctor Campos, Ray Jiang ほか（DeepMind）. "Human-level Atari 200x Faster." ICLR 2023. 被引用: S2 45 (2). https://arxiv.org/abs/2209.07550

[MemoryMaze, 2022/10] Jurgis Pasukonis, Timothy Lillicrap, Danijar Hafner. "Evaluating Long-Term Memory in 3D Mazes." ICLR 2023（S2 の DBLP 識別子）. 被引用: S2 66 (12). https://arxiv.org/abs/2210.13383

[Ni NeurIPS, 2023/07] Tianwei Ni, Michel Ma, Benjamin Eysenbach, Pierre-Luc Bacon（Mila、Princeton University）. "When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment." NeurIPS 2023. 被引用: S2 88 (14). https://arxiv.org/abs/2307.03864

[MemoryGym JMLR, 2023/09] Marco Pleines, Matthias Pallasch, Frank Zimmer, Mike Preuss（TU Dortmund ほか）. "Memory Gym: Towards Endless Tasks to Benchmark Memory Capabilities of Agents." JMLR 26 (2025)（読んだのは arXiv v6）. 被引用: S2 22 (3). https://arxiv.org/abs/2309.17207

[AMAGO ICLR, 2023/10] Jake Grigsby, Linxi Fan, Yuke Zhu. "AMAGO: Scalable In-Context Reinforcement Learning for Adaptive Agents." ICLR 2024（要旨だけ）. 被引用: OA 88. https://arxiv.org/abs/2310.09971

[PPO-37 blog, 2022/03] Shengyi Huang, Rousslan Fernand Julien Dossa, Antonin Raffin, Anssi Kanervisto, Weixun Wang. "The 37 Implementation Details of Proximal Policy Optimization." ICLR 2022 Blog Track. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/

### 公開実装・公式文書・issue

[CleanRL@fe8d8a03, 2026/04] vwxyzjn/cleanrl, commit fe8d8a03（2026-04-20）. `cleanrl/ppo_atari_lstm.py`、`cleanrl_utils/atari_wrappers.py`、`benchmark/ppo.sh`. https://github.com/vwxyzjn/cleanrl

[CleanRL文書, 2026/12] CleanRL. "Proximal Policy Gradient (PPO)."（取得 2026-12-02、原稿 `docs/rl-algorithms/ppo.md`）. https://docs.cleanrl.dev/rl-algorithms/ppo/

[SB3-contrib@a8af6368, 2026/10] Stable-Baselines-Team/stable-baselines3-contrib, commit a8af6368（2026-10-26）. `sb3_contrib/ppo_recurrent/`、`sb3_contrib/common/recurrent/`、`docs/modules/ppo_recurrent.md`. https://github.com/Stable-Baselines-Team/stable-baselines3-contrib

[SB3文書@95a40163, 2026/11] DLR-RM/stable-baselines3, commit 95a40163（2026-11-28）. `docs/modules/ppo.md`. https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html

[Acme@1bc05bea, 2026/11] google-deepmind/acme, commit 1bc05bea（2026-11-12）. `acme/agents/jax/r2d2/`、`acme/agents/tf/r2d2/learning.py`、`acme/adders/reverb/sequence.py`. https://github.com/google-deepmind/acme

[SEED-RL@0e1e0ac9, 2022/11] google-research/seed_rl, commit 0e1e0ac9（2022-11-29）. `agents/r2d2/learner.py`、`atari/networks.py`、`common/utils.py`. https://github.com/google-research/seed_rl

[Dopamine@1cba1f9a, 2026/11] google/dopamine, commit 1cba1f9a（2026-11-12）. https://github.com/google/dopamine

[TorchRL@6ffc7a21, 2026/12] pytorch/rl, main の commit 6ffc7a21（2026-12-01。引いたパスは v0.15.0 にもあることを確認）. `torchrl/modules/tensordict_module/rnn.py`、`torchrl/envs/transforms/_env.py`、`torchrl/data/replay_buffers/sample_units.py`、`docs/source/reference/recurrent_state_lifecycle.rst`、`tutorials/sphinx-tutorials/dqn_with_rnn.py`. https://github.com/pytorch/rl

[RLlib@8a4e3f26, 2026/12] ray-project/ray, commit 8a4e3f26（2026-12-02）. `rllib/core/rl_module/default_model_config.py`、`rllib/connectors/common/`. https://github.com/ray-project/ray

[PureJaxRL@31756b19, 2024/09] luchris429/purejaxrl, commit 31756b19（2024-09-09）. `purejaxrl/ppo_rnn.py`. https://github.com/luchris429/purejaxrl

[popjaxrl@12e5d42b, 2023/12] luchris429/popjaxrl, commit 12e5d42b（2023-12-05）. `algorithms/ppo_gru.py`. https://github.com/luchris429/popjaxrl

[SampleFactory@cb3e914c, 2026/11] alex-petrenko/sample-factory, commit cb3e914c（2026-11-29）. `sample_factory/cfg/cfg.py`、`sample_factory/algo/learning/rnn_utils.py`. https://github.com/alex-petrenko/sample-factory

[scalable_agent@6c0c8a70, 2019/03] google-deepmind/scalable_agent, commit 6c0c8a70（2019-03-13）. `experiment.py`. https://github.com/google-deepmind/scalable_agent

[CleanRL issue #276, 2022/09] vwxyzjn/cleanrl issue #276（open）. https://github.com/vwxyzjn/cleanrl/issues/276

[CleanRL issue #506, 2025/03] vwxyzjn/cleanrl issue #506（closed）. https://github.com/vwxyzjn/cleanrl/issues/506

[SB3-contrib issue #113, 2022/10] Stable-Baselines-Team/stable-baselines3-contrib issue #113（open）. https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/issues/113

[SB3-contrib issue #210, 2023/10] Stable-Baselines-Team/stable-baselines3-contrib issue #210（closed）. https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/issues/210

[TorchRL issue #1406, 2023/09] pytorch/rl issue #1406（closed）. https://github.com/pytorch/rl/issues/1406

[TorchRL issue #2372, 2024/08] pytorch/rl issue #2372（closed、修正は PR #2376）. https://github.com/pytorch/rl/issues/2372

[TorchRL issue #3711, 2026/05] pytorch/rl issue #3711（closed）. https://github.com/pytorch/rl/issues/3711
