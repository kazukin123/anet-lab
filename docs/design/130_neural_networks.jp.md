# ニューラルネットワーク

> 主たる観点: 機能単位（Networkとmodule。内部の処理工程を時系列で併記）

## 1. はじめに

### 1.1 目的

本書は、設定からNetworkを構築し、TensorDictをNetwork BodyとHeadへ流すANETのニューラルネットワーク基盤を説明する。
moduleの物理配置、構築時の検証、forward、clone/sync、可視化の境界を一続きで理解できることを目的とする。

### 1.2 対象読者

- Network構成やmoduleを追加・変更する開発者
- Agent固有Headと共通Backboneの境界を確認する開発者
- shape、dtype、device、初期化、性能特性をレビューする担当者

### 1.3 記載範囲

現行の`NetworkConfig`、`NetworkBuilder`、Body/Branch/Block/Module、Head、forwardと可視化を扱う。
Agent共通の所有権は[Agentと学習](110_agents_and_learning.jp.md)、DQN固有のlossとNetwork構成は[DQN系Agent](200_dqn_agents.jp.md)を参照する。

## 2. 基本概念と外部contract

### 2.1 TensorDictとTensorSpec

Networkの入力と出力は、文字列キーからTensorへのmapである`TensorDict`で受け渡す。
`TensorSpecMap`は各入力キーのshape、dtype、値域を表す。EnvSpecから引き継いだObservation specを基礎とし、Agentが所有する追加入力specもNetwork構築前に同じmapへ加えられる。DefaultDQNのIQNでは、EnvのObservationではない`taus`をAgentが追加し、Actor/Learnerがforward直前に入力TensorDictのcopyへ注入する。

Agentは、そのNetworkへの入力として使うspecを選ぶ。ImageClsAgentでは、`vector`はLearnerが読む教師ラベルなのでNetworkの入力仕様から除き、画像の`grid`をNN入力にする。Envの観測と教師ラベルはそのまま保持する。

`NetworkBoundaryPreprocessor`はNetwork Bodyの入口で、次を担当する。

- 必要な入力キーの存在とspecを確認する。
- batch dimensionを含むshapeを検証する。
- raw指定されていない入力をNetwork向けの形式へ変換する。
- 元のObservationを変更せず、forward用TensorDictを作る。

### 2.2 frame stack入力の軸contract

spec の尺度と stack 軸の属性は、観測を作る側が宣言する。 [Forwarder と Perception](135_forwarder_and_perception.jp.md#22-観測の-spec)

`DefaultDQNAgent` は可視化用の Forwarder の出力 spec を Network の入力に使い、行動選択用と Sample 用をその spec と構築時に照合する。範囲から得たキーには、観測 1 枚や `prev_action` 1 つでも先頭に stack 軸があり、`stack_axis` は真になる。構築時の dummy input、Actor、Learner は batch 軸を加えた `[B, S, *original_shape]` を使う。

Network構成では、stack軸を暗黙に復元せず、目的に応じて次のmoduleを明示する。

| 入力と用途 | module構成 | Network上のshape |
|---|---|---|
| Vector stackをMLPへ入力 | `Flatten` | `[B,S,F]`から`[B,S*F]` |
| 連続Grid stackをConv2dへ入力 | `StackMerge` | `[B,S,C,H,W]`から`[B,S*C,H,W]` |
| Vector stackを時間方向Conv1dへ入力 | `Permute(0,2,1)`の後に`Conv1d` | `[B,S,F]`から`[B,F,S]` |

`Reshape`は任意shape変換の汎用moduleとして利用できるが、stack軸contractを復元するための必須処理ではない。

`StackMerge` は `[B, S, C, H, W]` を受け付ける。離散 Grid を整形する `NetworkBoundaryPreprocessor` は spec の `stack_axis` を参照し、one-hot 化したクラスと stack を channel へまとめる。この経路の branch は `[B, S*C, H, W]` を受け取る。連続 Grid や整形を無効にした Grid は stack 軸を保つ。

stack 軸を持つ入力が branch に届く場合、先頭 module が軸を扱う宣言を持たなければ、構築時に branch・module・キー・形を WARN に出す。`Flatten`・`StackMerge`・`Permute`・`Reshape` と、DropMerge の2つの Embedder は stack 軸を扱う。

離散値の入力は Network の入口で one-hot に変換する。spec の `min_values` の最小が −1 なら、−1 の要素を全ゼロにする。下限を省くか 0 以上を指定した場合はクラス番号をそのまま one-hot にする。負の下限は −1 だけを受け付ける。例えば離散 Vector の `prev_action` の数が 1 なら `[B, 1]` が `[B, クラス数]` になり、4 なら `[B, 4, クラス数]` になる。

整数のまま表を引くには `ids(raw)` を `Embedding` に渡す。入力は rank 2 または 3 で、長さ 1 の軸も残して末尾に必須の `embed.dim` を足す。出力は float32。−1 の位置は出力も表への勾配もゼロになる。重みは bias 無しの Linear と同じ `init.*` で初期化して転置する。既存の Linear の checkpoint はそのまま読めない。

先頭の block で、bind の各項が積を含まず離散入力を直接指す場合、全入力のクラス数が同じなら表の行数を自動で決める。その他の場合は `embed.num_classes` が必須。次元と行数は正の整数。行数は宣言した最大クラス数以上にできるが、番号の上限は最大クラス数 − 1 のまま。下限は −1 を許す鍵があれば −1、それ以外は 0。宣言が分からない場合は −1 から行数 − 1 までを許す。CPU と assert 有効時の CUDA では範囲を毎回検査する。Release の CUDA で表の外を引くと device-side assert が発生し得る。再起動して CPU または Debug で再現すると block と番号を確認できる。

### 2.3 BodyとHead

- Network Bodyは設定で定義されたbranch DAGを実行し、特徴量TensorDictを生成する。
- Network HeadはAgent固有の出力へ変換する。DQNのQ値、分位数、ImageClsのclass logits、PPOの方策のlogitsとvalueなどが該当する。
- 1つのNetworkから複数の出力を取るときは、`CompositeHeadFactory`で複数のHeadを並べる。中のHeadごとに、受け取るBodyの出力のキーを決める（[Headの合成](115_on_policy_learning.jp.md#4-headの合成)）。
- `Network`はBodyとHeadをまとめ、単一の`Forward(TensorDict)`を公開する。

`Network::Forward`と準備済み実行器は、Headの出力に`net.body.output`の公開特徴量を合わせて返す。Headの公開鍵を優先し、まだ無い鍵へBodyのTensorを浅く追加する。追加した特徴量はBodyのdtypeと勾配接続を維持し、Headに渡す際のFP32変換から独立している。既存の`q`・`q_dist`・logitsの精度は変えない。特徴量を別の学習経路へ渡す際のdetachは利用側が行う。

この分離により、共通Backboneを複数のAgent固有Headから利用できる。

NetworkForwardConfig はキーと選択済み ConfigData をコピーして保持する不変の搬送型で、具象設定型・解釈・検証を持たない。Network::CreateForwardExecutor(config, clock_kind, seed) は構築後の Module／Head に準備を委譲する。通常の部品は本体を直接呼び、設定を使う具象部品だけが私有の解釈済み enum・数値を持つ処理を返す。子 Module へも準備を伝達し、bind・依存閉包・trace・capture・FP32 保護は既存の計算本体を共用する。新しい設定の追加は利用する具象部品だけに閉じる。

CreateForwardExecutor は shared_ptr で所有された Network に対して呼ぶ。

公開のnn.hppはNNを使う側の契約を置く。Head の型、実行器、GraphViz 情報、重み初期化は公開の `anet/nn_head.hpp` に置く。Body の組み立てと標準 module の登録は `nn_impl.hpp` に置く。Module／HeadのCreateExecutorは、専用の実行器が不要ならnullptrを返し、通常の本体を直接呼ぶ。公開ヘッダには署名に必要な前方宣言だけを残す。Forward の実行状態は前方宣言で参照し、RunForwardはcpp内で既定／準備済みのBody・Head計算を共用する。

NetworkForwardExecutor は対象Networkの寿命を保持する。CreateForwardExecutorは名前付き設定と時計種別を部品の準備時に使い、実行器は準備済み処理とNetwork別の内部Stateを保持する。既定設定では部品を準備せず、State・時計種別を持たず、clock_kindとseedを使用しない。重みは既存Moduleを参照し、clone先は別に準備する。実行中の設定切替は行わない。

NetworkForwardCallInfoは時計値・episode_start・行対応だけを持つ不変クラスで、別文で生成してForward(input, info)へ渡す。WithRowMappingは全Paramsをコピーして行対応だけを置換する。内部ContextはStateポインタとCallInfoのconst参照を持ち、時計種別を含まない。Impl内のMakeContextはTensorコピー・抽選・State更新・演算をせず、参照のlifetimeは同期Forward内に限定する。Tensorストレージは呼び出し中に変更しない。

既定の Network::Forward(input)／ForwardUpTo(input, branch_key) は内部へ NetworkForwardContext::GetDefault() を伝え、Noisy は μ-only で動く。dummy 実行、追加診断、対象外 Agent、既存の TensorDictFunction も既定経路を使う。名前付き設定を Context で渡す経路は削除する。設定取得に RTTI・dynamic_cast・型トークンを使わず、State 内部の既存の型管理は維持する。参照存在は設定読込時、使用する項目内容と利用時制約は具象の準備処理、実データの shape/device・時計値は演算時に検証する。ValidateForwardReuse は各部品へ再利用検証を委譲する。

### 2.4 設定記法

`net.branch.[items].token_mask_key = ids` と書くと、整形前の入力または先行 branch 出力の [B,N] からマスクを作る。整数は −1 以外、bool は真が有効。マスクだけが読む離散入力は one-hot に広げない。`net.block.[TransEnc].token_mask_key` はその block の全使用箇所でその呼び出しだけを差し替える。両方省けばマスク無し。branch の指定が無くても block の指定は効く。

`NetworkConfig`は主に次の情報を解決する。

- `net.block.[name].type`: 再利用可能なblock定義
- `net.body.[name].structure`: blockを`>`で接続する直列構造
- branchのbind term、`bind_concat_dim`、raw key、出力key
- block/branch単位のconfig profile

structureに現れたblockは、module factoryが読み終えたあとに閉じたスキーマを検証する。読まれない設定キーがあれば、typeを与えた項目の完全キー、type、読まれなかった欄の完全キーと値、そのfactoryが読むキーを示して構築時に止める。共有とAgentの設定を合成した場合も、各欄の診断にはその値を与えた側の完全キーを使う。`conv.out_channels`を`out_channels`と書いた場合も、`?=`か`=`かによらず止まる。複製や別の読み口の既読記録では、この検証を省かない。

structureに現れないblockは実体化せず、Runではそのスキーマを検証しない。既存blockのtypeだけを別の種類へ書き換えると、元の種類の設定キーが残り、使ったときに未読キーとして止まる。別名のblockを定義し、structureの側で選び直す。

config profileも参照されたときにだけ型・数値・必須項目・未読キーを検証する。構築情報は出典付きの生設定を保持し、ToJsonには他の生設定と同じ文字列値を記録するため、未参照の不正値をdumpで解析したり既読化したりしない。全体の未参照profileは在庫となり、そのbranchだけの未参照profileはRunの未読一覧へ残る。局所定義が上書きした元の設定キーは消費済みとする。

`bind`は`,`区切りのtermを入力し、各termでは`*`区切りのfactorをfeature-last elementwise productする。`*`は`,`より優先し、rank差は低rank側のbatch直後へsingleton次元を挿入して揃える。複数termはbranch単位の`bind_concat_dim`（既定1、負値可）で連結する。各termはbatch軸とfeature軸を持つrank 2以上を要求する。軸は最大rankで正規化し、batch次元0への連結は禁止する。末尾feature軸で連結するときは、低rank項のbatch直後へ不足するsingleton軸を挿入し、中間軸だけをbroadcastする。たとえば[B,K,F]と[B,A]を-1で結ぶと[B,K,F+A]になる。既存軸やbatchは拡張しない。

設定のJSON表現と`ToJson()`は`bind_terms`と`bind_concat_dim`を現行schemaとし、旧`bind_keys`は現行契約に含めない。

```properties
net.branch.[fusion].bind = main_feature * tau_embedding
net.branch.[merged].bind = fusion, context
net.branch.[merged].bind_concat_dim = -1
```

`(raw)`はfactorへ記述できるが、意味はkey-globalである。同じkeyを別branchから参照してもNetwork全体でraw扱いになる。structureはblock名を`>`でつなぐ直列の記法で、block反復（`(*N)`）を表せる。合流（積・連結）はbranchのbindで書く。実際の使用例は[apps/runner/config/nn.txt](../../apps/runner/config/nn.txt)と各Run設定を参照する。

## 3. コンポーネント定義

| コンポーネント | 定義 |
|---|---|
| `NetworkConfig` | block catalog、branch、出力key、config profileを保持するimmutableな構築情報 |
| `NetworkBuilder` | Config、入力spec、HeadFactory、deviceから完成したNetworkを構築する入口 |
| `NetworkBodyBuilder` | branch依存を解析・検証し、実行順を確定したBodyを構築する |
| `NetworkBody` | 入力整形後、branchを順に実行して特徴量TensorDictを作る |
| `NetworkBranch` | bind termのfactor積とterm連結を行い、1本のNetworkStructへ入力して結果を登録するDAG node |
| `NetworkStruct` | orderedなNetworkBlock列を実行する |
| `NetworkBlock` | 名前と1つのNetworkModuleを束ねる |
| `NetworkModule` | Tensorを受け取りTensorを返す多態的なNN module |
| `NetworkModuleRepository` | type名からNetworkModuleFactoryを解決するprocess registry |
| `NetworkHeadFactory` | dummy feature から Agent 固有の Head を構築する。`CanUseNoisyBody()` の既定は true。状態価値のように false を返す場合、NetworkBuilder は Head を作る前に Body の Noisy 層を検出して構築を止める |
| `NetworkHead` | Body featureをAgent固有出力へ変換する |
| `CompositeHeadFactory` | 名前・受け取るキー・factoryの組から、複数のHeadを1つのHeadにまとめる |
| `Network` | BodyとHeadを所有し、forward、clone、hard/soft copy、GraphVizを公開する |
| `NetworkForwardExecutor` | 対象Networkの寿命と用途別の準備済み処理を保持する公開実行器 |
| `NetworkModuleExecutor`／`NetworkHeadExecutor` | 内部のModule／Head作者が満たす実行interface。CreateExecutorで生成し、不要なら本体を直接呼ぶ |

## 4. コードマップ

| 領域 | 主なファイル |
|---|---|
| 利用側の公開Config・CallInfo・Network・Executor・診断・Builder | [nn.hpp](../../src/core/base/include/anet/nn.hpp) |
| Module／Head実装側のinterface・Body/Branch/Block/Repository | [nn_impl.hpp](../../src/core/base/src/nn_impl.hpp)、[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) |
| module実装と登録 | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) |
| Agent向けHead | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp)、[nn_head.cpp](../../src/core/base/src/nn_head.cpp) |
| DQN系Head | [dqn_heads.hpp](../../src/algo/dqn/src/dqn_heads.hpp)、[dqn_heads.cpp](../../src/algo/dqn/src/dqn_heads.cpp) |
| TensorDict共通処理 | [common.hpp](../../src/core/base/include/anet/common.hpp)、[common.cpp](../../src/core/base/src/common.cpp) |
| Tensor補助処理 | [tensor_util.hpp](../../src/core/base/include/anet/tensor_util.hpp)、[tensor_check.hpp](../../src/core/base/include/anet/tensor_check.hpp) |
| 設定例 | [nn.txt](../../apps/runner/config/nn.txt)、[nn_cnx.txt](../../apps/runner/config/nn_cnx.txt) |
| unit test | [nn_test.cpp](../../src/core/base/src/nn_test.cpp) |

### 4.1 登録済みmoduleの分類

`InitNN()`は次の種類を`NetworkModuleRepository`へ1回だけ登録する。初回の登録が途中で失敗した場合は、以後の呼び出しも失敗する。Repositoryに同じtype名で直接登録すると例外になり、先に登録したfactoryが残る。

| 分類 | type例 |
|---|---|
| 形状・routing | `Flatten`、`Permute`、`Reshape`、`Slice`、`StackMerge`、`Dropout` |
| 活性化 | `ReLU`、`GELU`、`SiLU`、`Mish`、`LeakyReLU`、`Tanh` |
| 正規化・pooling | `GroupNorm`、`LayerNorm`、`LayerNorm2d`、`BatchNorm2d`、`GAP1D`（マスク時は有効位置の平均）、`GAP2D`、`MaxPool2d` |
| embedding | `Embedding`（整数の表引き）、`CosineEmbedding`、`HybridSpatialEmbedder`、`SpatialEmbedder`、`SpatialPositionalEmbedding2D` |
| layer | `Linear`、`Conv1d`、`Conv2d`、`ResBlock`、`CNBlock`、`TransformerEncoder` |
| token | `ClsAppend`（有効な先頭を追加）、`ClsExtract`（先頭が空きならゼロ） |

出力の大きさで指定するmax pooling（PyTorchの`AdaptiveMaxPool2d`）は登録していない。Atariの`AtariPool6`は、`MaxPool2d`（kernel 2・stride 2・padding 1）で代える。

この表はConfigのコメントではなく、現行の`InitNN()`登録内容を基準としている。

`CosineEmbedding`は`cos.num_basis`（既定64）を使い、taus `(B,K)`を`cos(πiτ)`の基底 `(B,K,n)`へ変換する。後段の射影と活性化は既存の`Linear`、`ReLU`、`SiLU`などを設定で接続する。

## 5. 静的構造

```mermaid
classDiagram
direction LR

class NetworkBuilder
class NetworkConfig
class Network {
  +CreateForwardExecutor(config, clock_kind, seed)
  +Forward(input, capture)
  +Clone(device)
  +CopyTo(target)
  +SoftCopyTo(target, tau)
}
class NetworkBody
class NetworkBranch
class NetworkStruct
class NetworkBlock
class NetworkModule
class NetworkModuleRepository
class NetworkHead
class NetworkHeadFactory
class NetworkForwardExecutor {
  +Forward(input, info, capture)
}
class NetworkForwardState {
  <<internal>>
}
class NetworkForwardContext {
  <<internal>>
}
class NetworkForwardCallInfo
class NetworkModuleExecutor
class NetworkHeadExecutor

NetworkForwardExecutor --> Network : lifetime
NetworkForwardExecutor o-- NetworkForwardState : named Network/purpose
NetworkForwardExecutor ..> NetworkForwardCallInfo
NetworkForwardExecutor --> NetworkModuleExecutor : fixed calls
NetworkForwardExecutor --> NetworkHeadExecutor : fixed call
NetworkModule --|> NetworkModuleExecutor
NetworkHead --|> NetworkHeadExecutor
Network ..> NetworkForwardExecutor : prepares named/default
NetworkBuilder ..> NetworkConfig
NetworkBuilder ..> NetworkModuleRepository
NetworkBuilder ..> NetworkHeadFactory
NetworkBuilder ..> Network : 構築
Network *-- NetworkBody
Network *-- NetworkHead
NetworkBody *-- NetworkBranch
NetworkBranch *-- NetworkStruct
NetworkStruct *-- NetworkBlock
NetworkBlock *-- NetworkModule
NetworkHeadFactory ..> NetworkHead : dummy featureから生成
```

Repositoryが管理するのはfactoryであり、学習中のmodule instanceやparameterではない。実体のNetworkとparameterはAgent側のResourceとして所有される。

## 6. 処理フロー

### 6.1 Network構築

DefaultDQNのHead設定はAgent配下の `head.init.*` / `head.projection.*` / `head.use_dueling` が読み口である。skipは `skip.head.init.*` / `skip.head.projection.*` と `skip.head.use_dueling`（bool）・`skip.network_mode` を使う。Bodyの配線は `net.*` / `skip.net.*` が所有し、Head設定をNetworkConfigへ混在させない。

```mermaid
sequenceDiagram
    participant A as AgentFactory
    participant B as NetworkBuilder
    participant C as NetworkBodyBuilder
    participant R as NetworkModuleRepository
    participant D as NetworkBody
    participant H as NetworkHeadFactory

    A->>B: BuildNetwork(config, input_specs, head_factory, seed, device)
    B->>C: branch DAGを構築
    C->>R: block typeごとにfactoryを解決
    R-->>C: NetworkModuleFactory
    C-->>B: NetworkBody
    B->>D: dummy inputをforward
    D-->>B: dummy features
    B->>H: CreateHead(dummy_features)
    H-->>B: NetworkHead
    B-->>A: deviceへ配置したNetwork
```

dummy forwardにより、設定で省略可能な入出力次元を実Tensor shapeから確定し、Headの入力shapeを構築時に検証する。

`seed`はNetworkの構築情報として保持され、`Clone()`時にも再利用される。module固有乱数は1 Network 1個の`ModuleRandomSource`からpurpose名ごとに遅延生成される。spectral normalizationは`"spectral_norm"` streamだけを使うため、parameter初期化が使うglobal torch RNGを消費しない。DefaultDQN / Rainbow / ImageClsはAgent seedから`"network"`、MuZeroは`"network.rep"` / `"network.dyn"` / `"network.pred"`を導出する。

### 6.2 Forward の事前準備

```mermaid
sequenceDiagram
    participant C as Actor/Learner initialization
    participant N as Network
    participant M as Concrete Module/Head
    participant E as NetworkForwardExecutor
    C->>N: CreateForwardExecutor(config, clock_kind, seed)
    alt default setting
        N->>E: direct calls, own Network (no State)
    else named setting
        N->>M: CreateExecutor(config, clock_kind)
        M-->>N: private prepared execution or direct body
        N->>E: fix calls, own State and Network
    end
    E-->>C: execution
```

### 6.3 Forward

マスクは forward ごとに呼び出し情報で渡す。`ClsAppend` の個数だけ差し替え用にも先頭に真を加える。`TransformerEncoder` は全層で空きの key を除く。全空行では射影の bias ごと注意の項をゼロにし、残差と FFN は通す。空きの query の値は保証しない。

#### Slice

次の例では `encoded` の出力 [B,32,64] をそのまま残し、位置 4〜11 を [B,8,64] として取り出す。

```ini
net.block.[SliceItems] : type = Slice
net.block.[SliceItems] : slice.dim = 1
net.block.[SliceItems] : slice.start = 4
net.block.[SliceItems] : slice.length = 8
net.branch.[part] : bind = encoded
net.branch.[part] : structure = SliceItems
net.body : output.[portion] = part
net.body : output.[whole] = encoded
```

3 キーは符号付き 64 ビット整数で必須。軸は 0 始まりで負なら末尾から数える。バッチ軸と存在しない軸は指定できない。軸長 S に対して `0 ≤ start ≤ S`、`0 ≤ length ≤ S − start` を構築時と実行時に検査する。終端は含めず、長さ 0 や 1 でも軸を残す。型・デバイスを保ち、勾配は元の位置で他の経路と加算する。空の直後に ClsExtract を置くと構築に失敗する。

`NetworkModule::GetTokenMaskHandling() const` は `TokenMaskRule` を返す。従来の `TokenMaskHandling`（既定は未宣言）か、Slice の `TokenMaskSlice{dim,start,length,description}` を宣言する。`description` は Branch 名と設定の完全キー・指定値を含む診断文を参照する。宣言元の `SliceModule` が文字列を所有し、その Module が生きている間だけ参照できる。

マスクがあれば切る前の [B,N,...] と [B,N] の先頭 2 軸を照合する。軸 1 ならマスクも同じ範囲に切り、特徴軸なら保つ。ID の [B,N] にも使える。Permute 後も token は軸 1 とみなす。注意・集約・先頭追加が要求する 3 次元の条件は変わらない。

後続の `token_mask_key` には Branch 入り口に対応するマスクを渡す。ClsAppend と Slice を通過順に反映し、差し替えはその Block だけに効く。集約すると変換履歴も終わる。Slice 自身には差し替えを指定できず、マスクを使った注意や集約にも数えない。Branch 指定が残っていれば `part/token_mask` を参照できる。

#### マスクの集約と公開

`GAP1D` は有効位置だけの平均（全空行はゼロ）を取り、追加した先頭も数える。`Flatten` は空きをゼロにする。この二つと `ClsExtract` でマスクは終了する。終了しなければ `items/token_mask` のように branch 名の下に bool で出す。後続のマスク指定と body の出力対応から参照でき、head には float32 の 1 と 0 で届く。空きの中身が結果に入らないのは、未宣言の block を通らず、注意と集約のすべてにマスクが届き、その位置がどのマスクでも空きの場合に限る。

```mermaid
sequenceDiagram
    participant C as Actor/Learner
    participant E as NetworkForwardExecutor
    participant R as internal RunForward
    participant P as BoundaryPreprocessor
    participant B as NetworkBody
    participant H as prepared Head/body
    C->>C: construct immutable CallInfo
    C->>E: Forward(input TensorDict, info)
    E->>E: MakeContext(info)
    E->>R: RunForward(body, input, context, fixed calls)
    R->>B: Forward(input, context, fixed calls)
    B->>P: Format(raw input)
    P-->>B: formatted TensorDict
    B->>B: execute branches in dependency order
    B-->>R: feature TensorDict
    R->>H: Forward(features, context)
    H-->>R: Agent TensorDict
    R-->>E: output
    E-->>C: output
```

capture で `nn_trace/` を要求すると、branch の入力と描画できる block の出力を収集できる。要求しない forward では作らない。

通常の DQN と QR-DQN では Body が `dueling_value` と `dueling_advantage` を公開すると、Dueling Head が両者を FP32 で直接合成する。Network の同名出力には Body の元の型が残る。`features` を併記すれば `head.use_dueling=false` で特徴射影へ切り替えられる。[形状と設定例](200_dqn_agents.jp.md#body-で-v-と-a-を計算する場合)を参照。

## 7. 設定・lifetime・エラー・性能特性

### 7.1 構築時の検証

マスクの空の指定、未知の鍵、循環、マスクを読まない block への指定、実数の鍵を拒否する。注意・集約・先頭追加では [B,N,D] と [B,N] の先頭 2 軸を照合する。整数入力の下限が未指定か、宣言された下限の最小値が −1 より大きいときに WARN を出す。マスクの扱いが未宣言の block、使い道のない branch マスクも WARN で知らせる。未宣言でもマスクは後続に渡す。

- 未登録のmodule type、存在しないblock、解決不能なbind key、循環branchは構築時に失敗させる。
- input spec の key が bind factor、使用中の branch・block の `token_mask_key`、直接の `net.body.output` mapping のどれからも参照されない場合は、key ごとに Run 中 1 回だけ WARN する。この診断は書き忘れの候補を示すだけで、最終出力への到達性や意味的寄与を保証しない。
- bind積はfactor間のbatch sizeを検証する。複数termの連結は最大rankで`bind_concat_dim`を正規化し、範囲、batch次元でないこと、term間batch sizeを明示検証する。それ以外のbroadcast/concat shape不整合はlibtorchのエラーとして扱う。
- input specと実入力TensorDictのshape/dtypeが一致しない場合はNetwork境界で検出する。
- IQN Headはrank 3 `(B,K,D)`、IQN Dueling Headはvalue/advantageのB/K一致を局所入力契約としてdummy forward時に検証する。これは`taus`が最終出力へ意味的に寄与することの証明ではない。
- 重み初期化の `mode` は次のように選ぶ。`default` は層自身の初期値を使い、`constant` は全要素を `constant_val` にする。`xavier` は入出力数に応じた一様分布、`he` は出力数（fan-out）と `nonlinearity` に応じた正規分布、`trunc_normal` は指定範囲で打ち切った正規分布から引く。`orthogonal` は直交初期化した重みに gain を掛ける。`variance_scaling` は目標分散を `variance_scale / fan_in` とする一様分布で重みを初期化し、bias を 0 にする。倍率の既定は `1.0`。Conv の `fan_in` はグループ当たりの入力チャネル数とカーネルの要素数の積である。
- `variance_scaling` で初期化できる重みは、出力軸と入力軸を持つ float16、bfloat16、float32、float64 のテンソル。空でない重みでは、一様分布の半幅が要素型の最小正値以上かつ最大値の半分以下に収まる必要がある。抽選には指定の半幅以下で要素型が表現できる最大の半幅を使う。実際の分散は要素型の精度によって目標値からずれることがある。条件を満たさない場合は初期化前に止め、指定倍率と適用できなかった条件を示す。
- block は最初の forward で、`variance_scaling` を使う各層について、型と形状に応じた条件を登録前に検査する。条件違反の診断には `net.block.[res1].init1.variance_scale` のように値を与えた完全キーを出し、同じ block を呼び直したときもその初期化の失敗を返す。
- `ConfigReader<WeightInitConfig>` は初期化設定の完全キーを欄ごとに記録する。`ValidateWeightInitConfig` は方式と `nonlinearity`（`relu`、`linear`、`tanh`、`leaky_relu`）を検査し、全方式で数値の有限性、`trunc_std > 0`、`trunc_a < trunc_b`、`variance_scale > 0` を要求する。直接指定した設定も `WeightInitializer` が適用前に検証し、読み取りの記録が無い欄は相対キーに ` (not read from config)` を添えて報告する。`orthogonal` の `manual_gain <= 0` は引き続き gain の自動選択を表す。
- Linear射影の `noisy.enabled` と `noisy.sigma0` は `ValidateLinearProjectionConfig`（`nn.hpp`）でNetwork構築前にも検証できる。bool変換と有限・非負sigmaの検証は `nn_modules.cpp` の同じ読取り処理を使い、射影の通常構築と事前検証で重複しない。呼出元は診断用の論理キーを渡せる。無効な射影でも明示不正値を拒否し、事前検証ではNetwork・重み・乱数を作らない。NN実行設定のmode/hold/share/countは従来どおり利用側の準備で検証する。
- `Linear`、`Conv1d`、`Conv2d`、`ResBlock`、`CNBlock`、`TransformerEncoder`の`weight_norm.mode`は `none` で重みをそのまま使う。`spectral` は最大特異値の推定値で正規化し、`spectral_cap` は最大特異値の推定値の絶対値が 1 を超えるときだけ重みを縮小する。未知値はkey、指定値、許容値を含めてfail-fastする。
- `spectral`はzero-init weightを構築時に拒否する。zero-initを維持する残差blockには`init2.mode=he`等を指定するか、`spectral_cap`を使う。
- TransformerEncoderでSNを使う場合は`tf.use_sdpa=true`を要求する。
- config profileはblockの出現順へ値を展開する。profile名や補間設定の誤りを暗黙に無視しない。

### 7.2 cloneとmodel同期

- `Clone(device)`は同じ構築情報とparameterを持つ別Network instanceを作る。
- `CopyTo`はhard update、`SoftCopyTo`はtauによるsoft updateを行う。
- SNを含む`SoftCopyTo`は、source/targetを変更する前に`tau`を検証し、`0 <= tau <= 0.1`または`tau=1`だけを許可する。bufferをlerpした後、targetのu/vを単位normへ戻す。SNを含まないNetworkの既存tau契約は変えない。
- Policy/Target Networkの更新時期と所有権は具象Agentが決める。
- Eval用cloneはsnapshotの一貫性を得る代わりにcopy時間と追加memoryを使う。

### 7.3 dtypeとdevice

マスク付きの MultiheadAttention は AMP の外で float32 で計算する。SDPA は AMP の型を保つ。マスク無しは従来どおり。

- Networkは構築後に指定deviceへ配置される。
- AMP/BF16の適用はActor/Learner側の実行contextとmodule設定の両方に依存する。
- BatchNormやLayerNormなど、数値安定性のためFP32実行を選べるmoduleがある。
- Observationの`uint8`から浮動小数への変換などはBoundaryPreprocessorのcontractとして扱う。

### 7.4 spectral normalization

SN対象はmoduleが所有するweightだけであり、Head、embedding、bias、normalization affine、layerscale、cls tokenは対象外である。ResBlockは`conv1` / `conv2` / `downsample`、CNBlockは`dwconv` / `pwconv1` / `pwconv2`、TransformerEncoderは各layerのQ / K / V / `out_proj` / `linear1` / `linear2`を独立に扱う。

u/vはnamed bufferで、専用RNGによる初期化後に15回power iterationする。SN計算はFP32・autocast OFFで行い、u/vの更新はtrain modeかつGradMode有効なforwardだけである。sigmaは毎forwardでweightから再計算し、weightへの勾配をdetachしない。`spectral`の実効weightは`W / sigma`、`spectral_cap`は`W / max(1, abs(sigma))`である。

`NetworkModule::GetSpectralNormEntries()`は既定空で、各対象moduleがweight、mode、u/vを公開する。Networkはbranch/block walkで完全layer名を付与する。parameter normは生L2に加えて、SN weightの寄与だけを実効weightへ置換した実効L2、feature/readout別の最大sigma、invalid-count device scalarを返す。SN layerがない場合、実効L2は生L2と一致し、sigmaは`NaN`である。

### 7.5 可視化と性能

- `MakeGraphViz`はNetworkのbranch、factorごとの依存edge、block、shape、parameter情報を構築情報から出力する。branch設定詳細を有効にした場合は`bind_concat_dim`も表示する。
- `GetTensorDictFunction`とforward captureはConv2d可視化やprobeからNetwork内部へ到達するseamである。
- forward、attention、主要blockはprofile対象であり、module追加時はshape/batch sizeに応じたcostを実測する。
- moduleを細分化しすぎたprofile rangeは測定noiseになるため、意味のある処理境界を選ぶ。

### 7.6 forward captureと部分forward

`Network` は `anet/forwarder.hpp` の `Forwarder` を実装する。共通の `Forward` に `TensorDict` と任意の `ForwardCapture` を渡すと、直接 `Network::Forward` を呼んだときと同じ出力と capture が得られる。入力の spec は Network の構築時に渡す。

`Network::Forward`、`NetworkForwardExecutor::Forward`、`Network::ForwardUpTo` は任意の `ForwardCapture` を受け取る。呼び出し側が完全一致の鍵、または末尾 `/` の接頭辞を要求し、`Wants`・`WantsAny`・`Add`・`Get`・`GetAll`・`Unfulfilled`・`Reset` で扱う。鍵1つに Tensor 1つを保持し、要求していない鍵や同じ鍵への2回目の `Add` は fail-fast する。`Get` は完全一致の値（未記入は undefined Tensor）、`GetAll` は接頭辞に一致した鍵と Tensor を記入順に返す。接頭辞 `X/` は `X` 自体に一致しない。

書き手は三つある。Bodyは各branch実行後に要求されたbranch名の出力をdetachして書く。moduleは`NetworkForwardContext`経由で素鍵の要求を確認し、診断値を書く。NetworkStructが与えた`<branch>/<block インスタンス名>`をmoduleの素鍵の後ろへ付けるため、`(*2)`の繰返しでも鍵は衝突しない。インスタンス名はcheckpointと同じ`<定義名>_<連番>`であり、nn_traceの描画番号は使わない。moduleの直接呼出しでは位置が付かない。branch名の`/`は構築時に禁止する。NetworkStruct は要求された `nn_trace/<branch>/00_Input` と `nn_trace/<branch>/<2 桁の描画番号>_<block>` を forward 順に書く。入力の rank は問わず、番号は描画可能な出力だけを数える。`WantsAny(prefix)` は、その配下へ一致しうる完全一致・接頭辞要求の有無を、鍵を組み立てる前に確認する。

capture は公開の forward の入口で Context に入り、Body の入口で結果だけを Reset し、要求を保持する。出口では完全一致要求が書かれていない場合、または接頭辞要求に1件も一致しない場合に、要求・到達branch・記入済み鍵・利用可能branch一覧を添えてfail-fastする。Head へ渡す Context には capture を入れない。capture を渡さない forward は位置文字列を生成せず、Actor の数値経路も維持する。

`Network::ForwardUpTo(input, branch_key, capture)`は既定ContextでFormat済み入力と対象branchのancestor closureだけを既存のトポロジカル順で実行し、そのstateを返す。閉包は`ComputeDependencyClosure`で一元化する。bind factorがinput specにも同名branchにも存在する場合は、構築時に入力を参照元として記録する。通常のForward、部分Forwardの依存探索と実行、構造図はこの参照元を使う。未知branchは指定名と`GetBranchNames()`の一覧を含めてfail-fastする。

`Network::ForwardOutputs(input, keys)` は、状態価値の推論などで Body の公開出力だけが要るときに使う。`keys` に `body.output.[名前]` の名前を並べる。入力を一度整形し、指定した各出力の依存先をまとめ、必要な branch を順に 1 回ずつ実行する。Head は通さず、指定した公開名の値だけを返す。入力を直接公開した場合は one-hot 変換などを施した値を返し、同名の branch があれば通常の Forward と同じく branch の出力を優先する。公開していない名前は拒否する。入力だけの名前は、公開していても `ForwardUpTo` の branch 名には指定できない。

部分 forward はマスクを作る branch もたどる。TransformerEncoder は公開定数 `kTransformerEncoderAttentionEntropyCaptureKey`（`TransformerEncoder/attention_entropy`）を使い、要求時だけ各層の入力と実効 Q/K 重みとマスクを `ComputeAttentionEntropy` に渡す。autocast 無効・NoGrad・FP32 で計算する。各 sample の有効な token の数を n とし、空きの key を除いた分布のエントロピーを ln n で割る。n が 2 未満の sample と空き位置の query を除き、残った query を head・sample をまたいで等しい重みで平均する。残らなければ NaN になる。マスクが無ければ n は系列長になる。 Encoder は層数長の FP32 Tensor を 1 回書き、確率行列は搬送しない。

可塑性統計はrank-2 `(N,D)` の特徴と指標要求集合を受け、detachしたFP32 CPU特徴から要求された統計だけを計算して呼出側でcacheする。srank系を要求しないstepではSVDを実行せず、δ=0.01 / 0.05 / 0.20を同時要求した場合も1回の`svdvals`とcumsumを共有する。結果の各値はoptionalであり、未計算フィールドを成立値として読めない。無印のsrankはδ=0.01を表す。

`ComputeParameterNormSplit(final_feature_branch_key)`は同じ依存閉包を使い、閉包内branchの学習parameterをfeature、閉包外branchとheadをreadoutとして、各群の生L2、実効L2、最大sigmaをFP32 device scalarで返す。forwardとRNGを使わず、`requires_grad`がfalseのparameterはnorm対象外とする。

### 7.7 Noisy Linear と実行状態

Body の `Linear` は `noisy.enabled=false`、`noisy.sigma0=0.5`、`force_fp32=false` を既定とする。Noisy は既存の weight/bias を μ として保ち、有効時だけ `sigma_weight` / `sigma_bias` を登録する。σ は符号付きの学習 parameter であり、初期値は weight/bias とも `sigma0 / sqrt(fan_in)`。初期 μ の名前・初期化・乱数順を維持する。

Body LinearとHeadが合成する具象LinearProjectionModuleは、そのprivateな設定型でnoisy.mode/hold/share/countを準備時に解釈する。利用する設定の型・列挙・値域・必要項目・episode/batch・時計種別の制約を準備時に検証する。未参照項目は検証しない。実体化した名前付き実行設定は新しい読み取り範囲を所有し、全具象部品の準備後に未読キーを拒否する。Noisy OFFでも明示された既知値は検証するが、利用しない実行方式の必須項目は要求しない。μ-onlyの未使用保持項目も必須にしない。

名前付き実行オブジェクト内部の `NetworkForwardState` は module 実体毎の ε と専用 RNG を持つ不透明な箱。call は時計が変わると再抽選、count は Actor の N 回毎、episode は Actor の `episode_start` が立った lane のみ再抽選する。同じ時計の再 forward は同じ ε を使い、同じ episode 境界を二度反映しない。count は episode 境界でリセットしない。保持中の shape/device 不一致と時計の逆行は fail-fast する。row_mapping は不変な NetworkForwardRowMapping とし、CPU の int64 index と元行数を構築時に検証して使用 device へ一度だけ転送する。射影は内部 index を公開しない SelectRows を使い、実行時は行数・device だけを確認する。GetIndices は検査用の独立した複製を返す。

規則的な反復では、元の行数・反復順と回数・転送先の種類と番号が一致する場合に、検査済みの表を共有できる。行数が正で各組と総行数が一致することを先に確認する。使用中の表を変更せず、転送完了後に読み、最後の利用まで保持する。任意の行番号を受け取る入口では引き続き各値を検査する。表はノイズや実行状態を保持しない。

解釈済み値は具象の準備済み処理が所有する。NN内部の PreparedModuleChildren<N> は子の準備結果と本体への固定した呼び先を管理し、PreparedHeadExecutor<Head, ForwardMethod, N> は指定した計算関数をコンパイル時に結び付ける。共通部品はDQN/Noisy/具体設定を解釈せず、全子が既定動作ならHead本体を直接呼ぶ。通常 forward に設定検索・解釈・設定用ロックはなく、設定元の寿命・変更・同名キーから独立する。

sample は `Linear(x, μ)` と factorized ε を使う `Linear(x*ε_in, σ)*ε_out` を分けて計算し、batch 毎の重み `[B,out,in]` を実体化しない。ε は batch 以外の軸へ broadcast され、IQN の全 τ に同じ ε が届く。μ-only と `GetDefault()` は σ を計算 graph に入れず、ε/RNG を消費しない。SN は μ だけを既存の FP32 境界で正規化する。`force_fp32` は Noisy の ON/OFF と独立であり、通常の AMP 継承と Head の FP32 境界を維持する。

clone・hard/soft copy・保存読込は μ/σ を含む parameter と既存 buffer を扱い、箱の ε・時計・RNG を含めない。コピーや snapshot 同期は再抽選の境界にならない。`GetNoisyParameterEntries()` の μ/σ 対応・weight/bias・branch metadata は optimizer と診断だけに使用し、実行設定の解釈へ流用しない。

`ComputeNoisyParameterStatistics(feature_key)` は feature の依存閉包と readout に分類し、weight/bias 別の σ mean-abs と L2 ratio を返す。ratio の μ 分母は σ を持つ射影だけを集計し、SN は実効 μ を使う。対象なしは NaN、分母ゼロは ratio だけ NaN。既存 weight norm は σ を除外する。

## 8. テストと拡張時の確認事項

Network の走査・正規化・重みのコピーは [RFD0211 の検証資材](../../src/core/base/testdata/rfd0211/README.md)で確かめる。

公開の拡張点は[フレームワーク全体概要の拡張点の表](010_framework_overview.jp.md#43-拡張点)を参照。

- [RFD0117検証資材](../../src/core/base/testdata/rfd0117/README.md): block/profileの参照時の閉じた検証、未参照の定義の扱い、出荷設定の検査。

Networkを変更する場合は次を確認する。

1. Configからの正常構築と不正設定のfail-fastをtestする。
2. dummy forwardと実forwardでshape/dtype/deviceが一致する。
3. clone、hard copy、soft copy後のparameterと出力を確認する。
4. train/eval modeでDropout、Normalization、DropPathの意味が正しい。
5. AMP/BF16とFP32の両経路を、対応するAgent testから確認する。
6. 新しいmodule typeを`InitNN()`へ登録し、設定例と名称を一致させる。
7. GraphViz/Traceを壊さず、必要なら可視化可能性を公開する。
8. bindを拡張する場合はparse、依存順、循環、実行shape、ToJson、GraphViz、未使用入力WARNを同じterm/factor契約で確認する。
9. マスクの参照も依存順・循環・部分 forward・未使用入力 WARN・構造図に含める。JSON では指定した branch と block にだけ `token_mask_key` を記録する。

実行設定の責任境界・独自 Module / Head の拡張テストは [RFD0084 検証手順](../../src/core/base/testdata/rfd0084/README.md)を参照する。

主なunit testは[nn_test.cpp](../../src/core/base/src/nn_test.cpp)にあり、Agentとの結合はDQN/ImageClsのtestでも検証する。

- nn_trace の要求と全値比較、Runner からの受け渡しの確認は [RFD0170 の検証資材](../../src/core/base/testdata/rfd0170/README.md)を参照する。

## 9. 関連文書

- [フレームワーク全体概要](010_framework_overview.jp.md)
- [Agentと学習](110_agents_and_learning.jp.md)
- [方策ベースの学習の共通部品](115_on_policy_learning.jp.md)
- [可観測性](140_observability.jp.md)
- [ReplayBuffer](150_replay_buffer.jp.md)
- [DQN系Agent](200_dqn_agents.jp.md)
- [PPO系Agent](230_ppo_agents.jp.md)
- [設定例: nn.txt](../../apps/runner/config/nn.txt)
- [TensorDict統一ADR](../adr/0002-tensordict-function-unify.md)
- [SDPA ADR](../adr/0004-sdpa-attention-via-aten.md)
- [dropout設定ADR](../adr/0007-nn-dropout-config-semantics.md)
- [WeightInit ADR](../adr/0008-weight-init-mode-string.md)
- [IQN bind積DAG ADR](../adr/0018-iqn-via-bind-product-dag.md)
- [NN Forward 事前準備 ADR](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)
