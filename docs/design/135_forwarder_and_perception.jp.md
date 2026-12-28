# Forwarder と Perception

> 主たる観点: Forwarder の構築と実行、DefaultDQN の観測の流れと履歴の所有

## 1. はじめに

### 1.1 目的

本書は、設定された部品の並びから Forwarder を構築し、DefaultDQN が観測を Frame と Q Network の Perception に加工する仕組みを説明する。行動選択で直近の観測を重ねる処理と、学習で保存済みの Frame を重ね直す処理を、データとその持ち主の両方から追えることを目的とする。

### 1.2 対象読者

- DefaultDQN の観測、履歴、ReplayBuffer との境界を変更する開発者
- Forwarder の部品や設定を追加し、shape、dtype、device の整合を確認する開発者

### 1.3 記載範囲

Agent、Actor、Learner の共通契約は [110 Agentと学習](110_agents_and_learning.jp.md)、Network 内部の入力と実行は [130 ニューラルネットワーク](130_neural_networks.jp.md)、保存・抽選・取り出しの詳細は [150 ReplayBuffer](150_replay_buffer.jp.md)、方策・学習更新・TempoRL は [200 DQN系Agent](200_dqn_agents.jp.md) を参照する。

製品コードで `BuildForwarder` を呼ぶのは、[DefaultDQNAgent](../../src/algo/dqn/src/default_dqn_agent.cpp) の経験受入れ・可視化・Actor 向けの構築と、[dqn::Learner](../../src/algo/dqn/src/dqn_learner.cpp) の Sample 向けの構築である。DefaultDQN の Learner は、学習、Replay 当てはまり診断、`SampleProbeObservation` を使う可塑性・方策変化・Noisy・Attention エントロピーの probe で、同じ Sample 用 Forwarder を再利用する。

[RainbowAgent](../../src/algo/dqn/src/rainbow_agent.cpp) は Actor に Perception 用 Forwarder を渡さず、Learner にも構築用の情報を渡さない。Actor は観測を device に移し、Learner は Sample の観測を使う。MuZero、ImageCls、[PPO](../../src/algo/ppo/src/ppo_network_model.cpp) もこの Builder を使用しない。PPO は観測の各キーに長さ 1 の stack 軸を自分で足す。これらの Agent が使う `Network` は共通の `Forwarder` を実装する。DefaultDQN の RND は経験の観測を直接選び、byte 観測の変換や正規化を [RND 側の実装](../../src/core/base/src/intrinsic_rnd.cpp) で行う。

## 2. 基本概念と外部契約

### 2.1 Forwarder と依頼

`Forwarder` の `Forward` は `TensorDict` を受けて変換する。Network も同じ口を実装する。同期呼び出し中の値は、実装が対応する範囲で `ForwardCapture` から取得できる。[Network の forward capture](130_neural_networks.jp.md#76-forward-captureと部分forward)

| ForwardKind | 入力 | 出力 |
|---|---|---|
| `FrameWithStatsUpdate` | 現在または次の観測 1 行分のバッチ | Env の観測のキーの一部または全部を、値を変えずに残した Frame。必要な正規化統計も更新する |
| `PerceptionFromSeries` | Actor・ReplayBuffer・可視化が作った束 | Q Network の入力となる Perception |

`ForwarderBuilder::BuildForwarder` は、依頼、観測 1 行分の spec、要求時だけ読む列の spec を受ける。`PerceptionFromSeries` では各部品に `GetRequiredSeries` で範囲を聞く。全ての部品が同じ 1 行分の spec を受ける。範囲を束の名前でまとめ、その束の spec から各部品へ届く spec を順に作る。作られた `SpecForwarder` は `GetInputSpecs`、`GetOutputSpecs`、`GetRequiredSeries` で構築結果を答える。[ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)

### 2.2 観測の spec

[TensorSpec](../../src/core/base/include/anet/common.hpp) の `shape` は batch 軸を除いた形である。`ToJson` は値のスケールと stack 軸の有無を `scale` と `stack_axis` に出す。[ADR 0085](../adr/0085-tensorspec-carries-value-scale-and-stack-axis-attributes.md) を参照する。

| 属性 | 意味 |
|---|---|
| `scale = Scaled` | 値を作る側または正規化がスケールを決めている。byte 画像や離散値の番号も含む。 |
| `scale = Unscaled` | 正規化でスケールをそろえる連続値である。整数 dtype と離散のキーには指定できない。 |
| `has_stack_axis = true` | batch 軸を除いた形の先頭が stack 軸であり、各位置が系列の 1 行に対応する。 |

### 2.3 Frame、Perception、開始の印

Frame は Env の観測のうち Agent が残すキーに、Agent が足した情報を合わせた 1 行分である。開始の印 `BatchState::episode_start` は、その lane の観測がエピソードの最初であることを示し、系列ストアへの書き込みに渡す。

束は、基準点の観測と、要求された範囲から取り出す値をまとめた `TensorDict` である。範囲で求めた値は `[B, S, *frame_shape]` で、`S=1` でも stack 軸を持つ。範囲の名前に指定されない観測キーは、基準点の値をそのまま持つ。束を Forwarder で加工すると Perception になる。IQN の `taus` は Network を呼ぶ側が足す。[LaneTimeTensorStore](155_lane_time_tensor_store.jp.md)

## 3. コンポーネント定義

| コンポーネント | 責務 |
|---|---|
| `ForwarderBuilder` | 設定順に部品を持ち、依頼ごとの実行体を作る |
| `ForwarderModuleFactory`、`ForwarderModule` | 設定から部品を作り、必要な範囲と部品の実行体を返す |
| `SpecForwarder`、`BuiltForwarder` | 入出力の宣言と要求範囲を持ち、データと spec を設定順に変換する |
| `DefaultDQNAgent`、`Actor`、`Learner` | Agent は受入れと可視化を担当する。Actor と Learner はそれぞれ行動選択と Sample の Forwarder を持つ |
| `LaneTimeTensorStore`、`ReplayBuffer` | Actor と ReplayBuffer がそれぞれ系列ストアを持つ。ReplayBuffer は保存に加えて学習用の抽選と束の取り出しを担当する |

## 4. コードマップ

| 役割 | ファイル |
|---|---|
| Forwarder の公開インターフェース、部品登録、依頼 | [forwarder.hpp](../../src/core/base/include/anet/forwarder.hpp) |
| Builder、図、標準部品とその Forwarder | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) |
| 観測の spec、JSON、開始の印 | [common.hpp](../../src/core/base/include/anet/common.hpp)、[common.cpp](../../src/core/base/src/common.cpp)、[rl.hpp](../../src/core/base/include/anet/rl.hpp)、[env.cpp](../../src/core/base/src/env.cpp) |
| lane ごとの系列ストア | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp)、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| 正規化と統計 | [scaler.hpp](../../src/core/base/include/anet/scaler.hpp)、[scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) |
| Agent の組み立て、経験受入れ、可視化 | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp)、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) |
| 行動選択と Learner での利用 | [dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp)、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp)、[dqn_learner.hpp](../../src/algo/dqn/src/dqn_learner.hpp)、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) |
| ReplayBuffer の公開 contract、prefetch、保存と抽出 | [rl.hpp](../../src/core/base/include/anet/rl.hpp)、[replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp)、[replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp)、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| Network と状態スイープの呼び出し元 | [nn.hpp](../../src/core/base/include/anet/nn.hpp)、[SweepedHeatMapObserver::Render](../../src/core/base/src/observers.cpp) |
| 基盤・Replay・DQN のテスト | [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp)、[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp)、[dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp)、[dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp) |
| 基準プロファイルと設定例 | [agent.txt](../../apps/runner/config/agent.txt)、[GridMaze.txt](../../apps/runner/config/GridMaze.txt)、[LunarLander.txt](../../apps/runner/config/LunarLander.txt) |

### 4.1 標準の部品

| 種類 | 動作 |
|---|---|
| `FrameStack` | 対象キーごとに基準点までの `count` 行を要求する。開始より前は開始の行で埋める。Forward の実行時は束の値を通す |
| `PrevAction` | 離散行動列から、基準点より前の `count` 行を `prev_action` として要求する。開始より前は −1 で埋める |
| `Series` | 観測または離散行動を相対範囲で要求し、束での名前を指定する。Forward の実行時は束の値を通す |
| `Normalize` | `none` は値を通す。`constant` は定数、`running` は観測統計を使う。対象は `Unscaled` の連続の浮動小数点値 |
| `DropKeys` | 経験受入れで指定キーをデータと spec から除く。Perception では入力に残っている指定キーだけを除く |
| `SetSpec` | 選択した用途とキーで `scale`、`min_values`、`max_values`、`labels` の宣言を変え、値を通す |

`SetSpec` の属性は 1 行分の形で検査する。範囲値は全要素共通の 1 値か 1 行の全要素分で指定する。ラベルは `Vector` では全要素分、`Grid` と `Sequence` では 1 行の先頭次元分を指定する。

## 5. 静的構造

```mermaid
flowchart LR
    A[DefaultDQNAgent] --> B[ForwarderBuilder]
    B --> M[ForwarderModule]
    B --> F[SpecForwarder]
    C[Actor] --> F
    L[Learner] --> F
    L --> R[ReplayBuffer]
    C --> H[Actor の系列ストア]
    R --> S[Replay の系列ストア]
```

## 6. 処理フロー

### 6.1 構築

Agent は Env の観測 spec で経験受入れの Forwarder を作る。出力には 1 つ以上のキーが必要で、Env にないキーや形・dtype の変更は認めない。残るキーの Env 宣言を Frame の spec として使う。受入れの `SetSpec` による変更は引き継がない。除外時はキー名と 1 行あたりの合計バイト数を INFO に出す。Frame の spec で可視化用の Forwarder を作る。行動選択用も試しに作り、範囲指定で作る束の spec をその入力と、出力を可視化用の出力と照合する。可視化用の出力が Q Network の入力の基準になる。

[DefaultDQN の Learner](../../src/algo/dqn/src/dqn_learner.cpp) は Frame の spec で Sample 用の Forwarder を作り、出力 spec を[可視化用の出力 spec](../../src/algo/dqn/src/default_dqn_agent.cpp) と照合する。`learner.enabled=false` でもここまでは行い、ReplayBuffer の構築とその入力の照合を省く。

学習時は Frame の spec と要求された範囲で ReplayBuffer を作る。上位エピソード記憶が有効なら、通常の Replay を `EpisodeCapturingReplayBuffer` で包み、これと記憶用の Replay を `MixedReplayBuffer` で組み合わせる。[`GetSampleObsSpecs`](../../src/core/base/src/replay_buffer_impl.cpp) が返す通常側（primary）の spec を Sample 用 Forwarder の入力 spec と照合する。

### 6.2 行動選択

DefaultDQN の Actor は初回に Env の仕様と届いた観測を照合する。必須キーの欠落は名前を示して拒否し、`NeedsObservation` が不要としたキーは省略できる。渡されたキーの行数、形、dtype を検査する。毎回 Frame のキーだけを計算 device に移し、履歴を使う場合は、その観測と CPU 上の開始の印を、lane 一式で系列ストアに書く。途中から使い始めた Actor は、最初に受け取った観測を自分の履歴の先頭にする。最新行を基準点に束を取り出す。たとえば 4 枚で開始が A、次が B なら、その lane の束は順に `[A,A,A,A]`、`[A,A,A,B]` になる。Forwarder が束を加工したあと、方策を呼ぶ。

行動列が要求される構成では、新しい行の行動を一時的に −1 として書く。方策の選択、skip と強制行動を反映したあと、Env に返す行動番号をその行へ書く。例えば開始の step で行動 2 を実行すると、次の step の `prev_action` の末尾は 2 になる。

### 6.3 経験の受入れ

受入れの `SpecForwarder` は、値を読むキーを `ReadsInput(key)` で、入力による状態更新の有無を `UpdatesStateFromInput()` で示す。既定はともに `true`。実際の並びの各位置に届くキーで判定する。素通し、`SetSpec`、`DropKeys` は値を読まず、状態も更新しない。例えば正規化してから落とすキーは、正規化の対象なら省略できない。

Agent は現在と次の観測を `FrameWithStatsUpdate` に渡して統計を更新し、ReplayBuffer が Frame・行動・info と開始の印を保存する。`DropKeys` で外したキーは保存しない。`active` がある場合は有効な行だけで統計を更新し、ReplayBuffer に渡す全行の現在と次の観測も Frame のキーに絞る。この依頼には範囲の収集がない。

### 6.4 Sample

ReplayBuffer は標本の位置と n-step 先を基準点に束を作る。TempoRL では skip の窓の終点でも束を作る。Learner は自身の device 上で束に同じ Sample 用 Forwarder を適用する。学習の probe では一様・非復元抽選で得た現在の観測を使う。

直前行動の最後はどの基準点でも 1 行前である。打ち切りや差し替えで終端観測を保存した場合、その終端行からは直前に実行した行動を取る。真の終端の後に次のエピソードの開始行を基準点にした場合、`prev_action` は −1 で埋まる。

### 6.5 可視化

Agent は受け取った観測から Frame のキーだけを計算 device へ移し、`MakeStartSeries` で開始直後の束を作る。`PrevAction` の各位置には −1 が入る。Forwarder の出力を Network に渡して可視化する。Run の `dot/` には `perception.structure.dot` と `perception.detail.dot` を記録する。

DefaultDQN の評価関数は呼び出し中だけ入力を借りる。呼び出し側は別名を含めて入力を保持し、書き換えない。関数は転送元を保持し、正常に戻った直後も回復可能な例外を受けた直後も CPU 入力を再利用できるようにする。出力を CPU で読むには、計算と読み戻しの完了を別に待つ。

## 7. 設定・lifetime・エラー・性能特性

### 7.1 設定キー

| 設定キー | 値と既定 |
|---|---|
| `perception.structure` | `stack > norm` のように書く。コード既定は空。出荷構成は `stack > norm` |
| `perception.block.[名前].type` | 部品の型 |
| `perception.block.[stack].count` | 1 以上。コード既定は 1、出荷構成は 4 |
| `perception.block.[stack].keys.mode` | `all` は全 Frame キー、`listed` は明示したキー。既定は `all` |
| `perception.block.[stack].keys.listed.names` | `listed` のときに、存在する Frame キーを 1 つ以上指定する |

他の部品の設定も `perception.block.[名前]` の下に置く。

| 部品 | 相対キー |
|---|---|
| `PrevAction` | `count` は 1 以上で、既定は 1。束での名前は `prev_action` |
| `Series` | `input_key`、`first`、`last`、`output_key`、`fill.mode` が必須。観測の `last` は 0 以下、行動は −1 以下。観測は `repeat_first` または `constant` で開始より前を埋める。行動は `constant` を指定する。定数は `fill.constant.value` に書く |
| `Normalize` | `mode = none` は正規化を省く。`constant` は指定した平均と標準偏差、`running` は観測から更新した統計で正規化する。コードの既定は `running`、出荷の基準プロファイルは `none`。 |
| `Normalize` の定数 | `constant.mean`、`constant.std`、`constant.use_clipping`、`constant.clip_range`。平均と標準偏差を指定する場合、各キーの 1 枚分の要素数と一致させる。 |
| `Normalize` の観測統計 | [既定値](../../src/core/base/src/forwarder.cpp)は `running.use_clipping = true`、`running.clip_range = 10`、`running.use_centering = false`、`running.epsilon = 1`、`running.use_robust_update = true`、`running.robust_warmup_count = 200`、`running.robust_std_threshold = 5`、`running.post_process_threshold = 10`。`running.post_process_type`（既定 `1`）は正規化後の変換を選ぶ。`0` はそのまま、`1` は符号を保って対数で圧縮（SymLog）、`2` は tanh、`3` は Softsign で大きな値を抑える。 |
| `DropKeys`・`SetSpec` | `keys` は加工するキーの一覧。 |
| `SetSpec` のスケール | `scale` は入力のスケール属性を `keep` で引き継ぎ、`Scaled` で調整済み、`Unscaled` で正規化対象の連続値として宣言する。 |
| `SetSpec` の範囲とラベル | `min_values.mode`、`max_values.mode`、`labels.mode` はそれぞれ `keep` で入力の属性を引き継ぎ、`set` で指定値に置き換える。置き換える値は `min_values.set.values`、`max_values.set.values`、`labels.set.names` で指定する。 |
| `SetSpec` の対象の種類 | `forward_kinds.mode` は `all` で全 ForwardKind に適用する。`listed` では `forward_kinds.listed.names` に適用する ForwardKind を指定する。 |

[観測正規化の診断値](../../src/core/base/include/anet/scaler.hpp)は、[Builder](../../src/core/base/src/forwarder.cpp) が並び順に部品を調べ、最初に値を返した部品のものだけを使う。1 部品が複数の観測キーを扱う場合、[辞書の正規化器](../../src/core/base/src/scaler_impl.cpp) は各キーの scalar から NaN を除いて平均する。すべて NaN なら 0、対象が空か、値を返さないキーがあれば取得できない。

| 鍵 | `running` での意味 |
|---|---|
| `obs_norm.count` | 統計に取り込んだサンプル数 |
| `obs_norm.mean_mean`、`obs_norm.std_mean` | 前者は要素ごとの平均を全要素で平均した値。後者は [各要素の標準偏差に `epsilon` を足した値](../../src/core/base/src/scaler_impl.hpp)の平均。既定の `epsilon = 1` では分散 0 の要素も 1 として数える |
| `obs_norm.clip_ratio` | 直近の計測でクリップした要素の割合 |
| `obs_norm.robust_outlier_ratio` | [外れ値の判定](../../src/core/base/src/scaler_impl.cpp)でしきい値を超えた要素の割合。統計からは該当する要素を含む行全体を除く。準備中は 0。準備後に全要素が正常なバッチを処理しても、割合は前回の記録値を保つ |
| `obs_norm.mean`、`obs_norm.std` | [単一テンソルの正規化器](../../src/core/base/src/scaler_impl.cpp) が返す要素ごとの平均と `sqrt(分散) + epsilon`のテンソル。辞書の正規化器はこの 2 つを転送しない |

[出荷設定](../../apps/runner/config/metrics_scalar.txt)で記録するのは上の 5 つの scalar である。

### 7.2 所有と寿命

学習用と評価用の Actor は、それぞれの系列ストアを持つ。保持する長さは、要求が最も古くまで届く行数に最新の 1 行を足した長さである。ReplayBuffer はその範囲を抽選の余白にも使う。 [上位エピソード記憶](216_top_episode_memory.jp.md)を使うとき、[Learner](../../src/algo/dqn/src/dqn_learner.cpp) は通常の Replay と記憶用の Replay に同じ系列の範囲を使う。両者の Sample の spec は[混合時に一致を確かめる](../../src/core/base/src/replay_buffer_impl.cpp)。

`running` の `Normalize` 部品は、最初の経験受入れ用の構築で、届いた対象キーごとに 1 枚分の形に対応する統計を用意する。その部品と、対象キーを加工する各 Forwarder が同じ `ObservationNormalizer` を共有参照で保持する。経験受入れが書き、学習・probe・可視化・学習用および評価用 Actor が読む。`Normalize` より前に `DropKeys` を置けば外したキーの統計は作らない。後ろに置けば受入れでは対象キーの統計を更新するが、Perception ではそのキーを使わない。`constant` の正規化器は依頼ごとに作り、Builder 経由の統計・診断の取得には経験受入れ用の正規化器を使う。Agent の checkpoint に Perception の履歴や正規化器の状態は含まれない。Agent の排他ロックは経験受入れと学習更新を囲み、可視化関数は共有ロック下で Perception を作る。Actor は行動選択用の Perception を Network 共有時のロックより前に作る。

### 7.3 構築時の検証とエラー

Builder は部品の種類、選んだブロックの未読キー、依頼の種類、入力 spec を検査する。`structure` で選ばなかったブロックの定義は[在庫として扱い](../../src/core/base/src/forwarder.cpp)、エラーにも WARN にもしない。範囲の名前が重複するとき、列・相対位置・埋め方の全てが一致すれば一つにまとめ、いずれかが異なればエラーとする。`RequireSameSpecs` は、指定した範囲の属性を直接比較する。Actor の入力データの形と dtype は、履歴に最初に書くときにも確認する。 `DropKeys` の未知キーは受入れの構築時に拒否する。全キーの除外はどちらの依頼でも拒否する。外したキーを `Series`、`FrameStack` の明示指定、`SetSpec` が Perception で参照すると構築に失敗する。受入れだけに適用する `SetSpec` は `DropKeys` の前でそのキーを指定できる。

### 7.4 device・dtype・性能

Actor は最新の観測のうち Frame のキーだけを device に移す。開始の印は CPU 上で参照する。ReplayBuffer は DefaultDQN では CPU に記録し、prefetch 使用時は Sample を prefetch 側で転送する。正規化は入力 device 上で 1 行分の統計を stack 軸にブロードキャストする。

## 8. テストと拡張時の確認事項

[forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp) で、登録、2 種類の依頼、範囲と束の形、統計、設定エラー、図を確かめる。[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) は標本と窓の終点、[dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp) は実際の Actor・Learner・可視化を通す。

[scaler_test.cpp](../../src/core/base/src/scaler_test.cpp) は正規化、[tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp) は lane ごとの履歴と系列の切り出しを検証する。`[forwarder]` のテストには [Env 共通の spec](../../src/core/base/src/env_test.cpp)、[CartPole](../../src/env/cartpole/src/CartPoleEnv_test.cpp)・[LunarLander](../../src/env/lunarlander/src/LunarLanderEnv_test.cpp)・[GridMaze](../../src/env/gridmaze/src/GridMazeEnv_test.cpp)・[DropMerge](../../src/env/dropmerge/src/DropMergeEnv_test.cpp)・[Atari](../../src/env/atari/src/AtariEnv_test.cpp) の観測や遷移、[Network の入出力](../../src/core/base/src/nn_test.cpp)もある。

固定入力の比較は [RFD0072 検証資材](../../src/core/base/testdata/rfd0072/README.md)、Run の比較は [RFD0097 検証資材](../../src/core/base/testdata/rfd0097/README.md) を参照する。

## 9. 関連文書

- [110 Agentと学習](110_agents_and_learning.jp.md)
- [130 ニューラルネットワーク](130_neural_networks.jp.md)
- [150 ReplayBuffer](150_replay_buffer.jp.md)
- [155 LaneTimeTensorStore](155_lane_time_tensor_store.jp.md)
- [200 DQN系Agent](200_dqn_agents.jp.md)
