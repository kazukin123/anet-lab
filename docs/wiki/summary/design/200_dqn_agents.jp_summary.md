---
title: DQN系Agent
page_kind: サマリ
material: "[[docs/design/200_dqn_agents.jp.md|200_dqn_agents.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/methods/prioritized_replay.md|優先度付き経験再生（PER）]]"
  - "[[docs/wiki/concepts/methods/noisynet.md|NoisyNetの観測]]"
  - "[[docs/wiki/concepts/methods/tau_sampling.md|τ配置とIQN比較]]"
  - "[[docs/wiki/concepts/methods/temporal_abstraction.md|行動の時間尺度]]"
updated: 2026-12-30
---
# DQN系Agent

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[DQN系Agent](../../../design/200_dqn_agents.jp.md) blob:56f6167c37bfe1c1beb21416f7a5e1fc559ead7b

## 要点

- Actor と Sample は Forwarder の要求に従って系列を取り出す。action_mask があれば最新行の合法手に選択と目標計算を限り、学習時に合法手のない行の値を 0 にする。
- DefaultDQN と Rainbow は Agent・Actor・Learner の契約を共有し、学習用 Network と目標値用 Network を使う。
- 方策が Q 値や分位点から行動を選び、行動時の情報を経験と学習・診断へ渡す。
- ReplayBuffer から N-step の Sample を引き、設定した更新方法に応じた目標値と損失を計算する。
- DefaultDQN では外的報酬の割引収益から状態価値 V を別に学べる。V の出力は行動選択・TD 目標・優先度に使わない。
- Actor が使用するモデルの同期、checkpoint に保存する状態、診断を計算するタイミングを区別する。
- DefaultDQN は可視化用 Perception の出力 spec から Network を構築し、行動選択・Sample と照合する。両 DQN の `learner.top_episode.enabled` で上位エピソード記憶を有効にし、記憶の行の `td.mode`（none・plain・sail）、下限の損失、margin 損失を組み合わせる。

## 内容

### 2. DQN系の概要と基本概念

- 非 spatial の ThompsonSampling 方策で QR を使う場合は、呼出しごと・laneごとにτを`[0,1]`から一様に1つ引き、同じτを全行動へ使う。`uqe.use_tail_mean=false`ではその分位、`true`ではその分位から上側の平均で比較する。
- Double DQN、N-step、PER、勾配clip、AMPなどはLearner設定で組み合わせ、Runの解決済み設定で確認する。
- DefaultDQN の Actor は観測と開始の印を系列ストアに書き、Forwarder から受け取った Perception を方策と補助情報に使う。Rainbow は観測を device へ移して方策へ渡す。
- 無効な行は合法手マスクを全真にして全 lane で推論と探索を行い、呼び手が結果を捨てる。履歴を使う Perception、skip、エピソード中ノイズを保つ Actor、Rainbow、step 診断は無効な行で停止する。学習では有効な行だけを取り込み、更新回数の加算量に有効な行の割合を掛ける。
- PER が有効で初期優先度が `actor_approx` なら、全 Actor が既存の出力から `float32[B,5]` のヒントを作る。列は実行した行動のスコア、Q 由来の V_q（通常は最大スコア、Munchausen 時は soft 価値）、実空間の Munchausen 項、内的 Q_sa、内的 V_q の順。combined では末尾 2 列が 0、分解時は先頭 3 列が外的 Head の値になる。
- 内側の Learner は、成分ごとの割引率の設定が定数か schedule かで `needs_return_recompute` を決め、schedule の成分だけ抽選時に収益を作り直す。QR・IQN の PER に書き戻す優先度は、current と target の分位点の平均の差の絶対値に `per.eps` を足した値から作る（§2.5）。

### 3. コンポーネント定義

- `DefaultDQNAgent` — scaler、target用Policy、Train Actor snapshotなどを組み合わせる設定可能なDQN系Agent。
- `IntrinsicRewardCoordinator` — DefaultDQNのprivateな入れ子。内的報酬の採点、β、補助学習、診断、保存・読込、Evaluation Traceの採点と写しをまとめる。
- `RainbowAgent` — DQN 系の共通部品の責務分担を確かめる2つ目の Agent。Run では使わない。
- `DqnComponentAssembler` — 具象 Agent の設定型を受け取らず、Head・方策・Actor・Learner の生成と値の振り分けを共通化する。
- `NetworkModel` — online/target Network、target更新、保存・読込をまとめるResource。
- `SpatialLadderSchedule` — 両端の時間の値と並べ方を所有し、laneのTensorと統計を保持する。
- `TDLearner` — 通常 Q 用に ReplayBuffer と optimizer を準備する。基底の `dqn::Learner` が更新・TBO の変換・`learn_step`・PER の β を管理する。
- `GenerateTaus` — IQNの5種のtau配置方式に従い、指定のdevice上にτを生成する自由関数。固定の範囲を受ける形と、laneごとの下限を受ける形がある。

### 5. 静的構造

- `LearnerInterface`は共通`anet::rl::Learner`、`DqnLearner`は内部`anet::rl::dqn::Learner`を表す。外側AgentはRunから見えるLearner facadeであり、共有mutexを取得してから内側Learnerを呼ぶ。

### 6. 主要フロー

- 共有Networkを使うActorはLearner更新との競合を避けるためshared lock内でPolicyを呼ぶ。clone Actorはprivate Networkを使い、forward中にsource Networkを参照しない。
- `DropKeys` で `action_mask` を外すと Replay にも保存しない。
- DefaultDQNは外側AgentでRewardをscaleし、ObservationNormalizerの統計を更新してから生Observationとscale済みRewardを内側へ渡す。Rainbowはこの前処理を持たず、同じinner Learner contractへ直接委譲する。
- Munchausen の target は hard action を選ばない。IQN は current、target、必要なら新たな online の順に τ を引く。無効時は forward 順と乱数消費を維持する。target の plasticity は skip の有無に応じて 3B 行か 2B 行を検査し、通常 next の B 行を返す。
- `Sync()`はstepを受け取らないため、強制同期後に最初に呼ばれたactionの`train_step`をage 0の基準にする。shared Actorと`sync_interval.*`未宣言のActorは定期snapshotを持たない。
- `learner.skip.sample_weight=uniform`が既定で、`kmax`では行ごとのskip lossへ`max_lengths / mean(max_lengths)`を掛ける。重みの和はBで、IS重みと積にする。TD値自体は変えない。PERは`|δQ| + learner.skip.priority_lambda * |δskip| + ε`で、係数の既定は0。同じIS重みを両lossへ掛ける。
- 全行の SAIL 項は通常の外的 TD 損失を掛ける行で、target 網の基準行動の外的 Q と割引収益や実行した行動の価値との差をクリップし、α 倍して n-step 収益に足す。`learner.sail` は既定無効。`metrics.scalar.@sail` で 4 組の指標を読む。
- 評価関数は、CPU から CUDA への観測の転送を、抜けるまでに一度だけ待つ。

### 7. DefaultDQNとRainbowの構成・設定

- Policy — `DefaultDQNAgent`はActorカタログとLearner targetを個別構成。epsilon-greedy、UQE、Thompson Sampling。`RainbowAgent`はActorごとのepsilon-greedyとLearner target用greedy。
- `intrinsic.enabled=false` では RND の Network・optimizer・統計を作らず、既知の診断値は NaN。分解・内的報酬スケーラの設定は検証し、診断対象の未使用の非既定値は 1 回警告する。
- IQN専用lossはcurrent側Nをsum、target側Mをmeanし、Huber項を`kappa`で除算する。`N = 1`では分散の不偏推定を使わず、`q_std`を明示的に0とする。分位数を持たない`quantile_mode=none`では`q_std`が成立しないため`NaN`を返し、0へ偽装しない。
- NoisyNet の σ は AdamW の専用 group で扱い、`learner.noisy_weight_decay` は既定 0。μ だけを使うときは σ を更新せず、標本から得た σ の勾配は全体の norm と clip に含める。checkpoint と snapshot に σ を含め、ε・時計・RNG は保存しない。引き継ぎには現在の optimizer 設定を使う。
- `learner.per.is_weight_norm_mode` は `max`（既定）・`mean`・`none` から選ぶ。
- 通常の DQN と QR-DQN で Body が `dueling_value`・`dueling_advantage` を公開すると、Head は射影なしで Q を合成する。`features` を併記すれば `head.use_dueling = false` で特徴入力へ戻せる。直接合成では Head の Noisy 射影を使えない。IQN は常に特徴入力を使う。
- `DefaultDQNAgent.state_value.enabled=true`（既定は無効）で online の Q と並べて V を作る。専用の target は持たない。Q の `state_value_context` か観測を入力とし、分位点 τ に依存する特徴、V の Noisy 層、FP16 の AMP は使えない。
- Replay はエピソード終了時に残っている行へ、環境の外的報酬を定数の `learner.gamma` で割り引いた収益を書き込む。V の教師はこの収益に `learner.state_value.reward_scale` を掛けた値で、n-step、内的報酬、報酬スケーラ、SAIL 項の影響は受けない。探索や過去の方策は混ざる。終了前に上書きされた行には教師が付かない。
- `learner.state_value.truncation_mode` の既定は打ち切りを除く `exclude`。好成績の局ほど上限に届く場合は低めに偏る。`terminal` は打ち切りの先の報酬を 0 とするため、正の報酬が続くと終わり際を過小評価する。真の終端ならどちらも教師に使う。
- V の損失は Replay 本体で教師がある行の重み付き二乗誤差の和を、その行数で割る。上位記憶の行は含めない。V 専用の AdamW を使い、`learner.state_value.feature_gradient` は既定の `stop` で共有特徴への勾配を切り、`merge` で Q 側の損失に加える。
- `NeedsObservation(key)` が `false` なのは、受入れで落とし、その前の正規化や稼働中の RND も読まないキーだけである。
- `NeedsExperience(uses_results)` が `false` なのは、学習停止中で、結果を使わず、経験で変わる統計やクリップ率も無い場合だけである。停止中も、有効な行があれば診断が NaN の結果を 1 件返す。
- Munchausen の target 方式では、行対応表を学習用と Replay 診断用に 1 枚ずつ使い回す。

### 8. lifetime・同期・保存読込

- 外側Agentが`NetworkModel`、Policy、inner Learner、scaler類、`IntrinsicRewardCoordinator`のlifetimeを所有する。 内側 Learner は、Agent の基の seed と用途ごとの名前から5種類の probe RNG を構築して所有し、購読の再設定でも保持する。
- outer Agentの共有mutexはLearner更新、shared Actor forward、clone/sync copyの境界を直列化する。
- V が有効なら第 4 版（`DefaultDQNAgent-4`）に V と専用 optimizer も保存する。V のない保存を有効で読むと 1 回警告し、V を初期値から学ぶ。逆は拒否する。倍率・割引率・打ち切りの扱いの変更は検出しない。V 無効では、価値の分解か動的スケーラを使うと第 3 版、それ以外は skip の有無で第 2 版か第 1 版を使う。
- optimizer は moment と step を引き継ぎ、学習率などには現在の設定を使う。RND の保存範囲は設計 212「保存と引き継ぎ」にある。
- `split`のoptimizerは通常の4役割に`primary_skip`を加え、追加optimizerのmoment・stepを保存する。4役割のcheckpointからsplitへは追加状態を初期化して一度WARNし、5役割からstop／mergeへの読込は拒否する。復元後は追加optimizerにも現在のlr・eps・betasを適用し、weight decayは0に保つ。stop／mergeの保存形式は変更しない。
- `RainbowAgent`は`Save()` / `Load()`をoverrideせず、基底Agentのno-opを使う。DefaultDQNと違いcheckpointに対応しない。
- NetworkのSN u/vはnamed bufferなので、DefaultDQN checkpointのonline/target Networkとともに保存・復元される。`Clone()`は構築seedを再利用して同じ構造を再構築してから、parameterとbufferを完全copyする。

### 9. 可観測性・性能・エラー

- step診断の`intrinsic.error`・`intrinsic.normalized_error`・`intrinsic.bonus`は群56の集約値とは別に、評価の遷移ごとの値を保持する。
- DefaultDQNは`train_actor_snapshot_interval`と`train_actor_snapshot_age`をActionInfoから公開する。定期snapshotがないActorでは両値を`NaN`とし、同期したactionのageは0になる。
- shared ActorのdeviceがAgent deviceと異なる場合は、cloneを有効にするか同じdeviceを指定する。
- IQN の margin ratio は行動選択に使った分位点が 2 本以上のときだけ成立する。可視化用の full query は数えない。両 Agent とも `learner.quantile_huber_kappa` は分位学習の有無を問わず有限かつ正とする。
- `35_agent_churn` の Q 由来指標を測る更新だけ、専用の乱数で 1 回抽選し、正規化を適用する。既定は 1,024 件。
- `metrics.scalar.@replay_fit` は 13 指標を既定 503 更新ごとに測る。PER 無効時の実 PER 平均と選択比は NaN。
- attention エントロピーの正規化には有効な token 数を使う。`metrics.scalar.@q_update` は最初の更新前と最後の更新後の online Q のパラメータ差の L2 ノルムと、それを更新前のパラメータの L2 ノルムで割った比を測る。共有部は一度だけ数え、分母 0 なら比だけが NaN。

### 10. テストと拡張時の確認事項

- 価値分解・報酬スケーラは RFD0121、構築・内的報酬・診断の責務は RFD0128、TD・QR・IQN の更新と目標は RFD0125 の検証資材で、数値や従来構成との一致、性能を確認する。
- skip の更新・重み・指標は RFD0103、TempoRL の窓・Actor・Learner は RFD0098 の検証資材で、checkpoint、Run、無効時の等価性を確かめる。
- Actorカタログ項目ごとのPolicy、source Network、shared/clone、`Sync()`契約をtestする。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [優先度付き経験再生（PER）](../../concepts/methods/prioritized_replay.md)
- [NoisyNetの観測](../../concepts/methods/noisynet.md)
- [τ配置とIQN比較](../../concepts/methods/tau_sampling.md)
- [行動の時間尺度](../../concepts/methods/temporal_abstraction.md)
