# RFD0233　NN の Branch でテンソルの連続範囲を切り出す

> 2026-12-20 起票。グリルで決定。診断と検査の細部は推奨案を採用。
> 起点は [課題 11a089　NN の Branch でテンソルの指定範囲を切り出せない](../management/issues/issue-20261220-11a089.md)。

## 1. 問題とゴール

複数の要素を一緒にエンコードした後、一方の Branch は全体を使い、もう一方は位置 4 から 8 個だけを使いたい。現在の [Branch の連結](../design/130_neural_networks.jp.md#L105) と [Permute・Reshape の登録](../../src/core/base/src/nn_modules.cpp#L3531) では要素を減らせない。既存の Branch 参照に汎用 Block `Slice` を加え、範囲の指定、元の値、勾配、token のマスクの対応を保証して起点の課題を解消する。

成功は §6 の形状・値・勾配・マスクの比較と不正構成の拒否がすべて通ること。学習成績の向上は判定に使わない。

### 非ゴールと退けた案

- Branch 間の重み共有は別の関心。同じ出力の参照で目的を満たせる。別入力に同じ重みを適用する要件が出たときに扱う。
- 任意位置の収集、間引き、軸の削除は連続範囲の取得に不要。位置の対応規則が別途必要になるので含めない。
- 軸の自動追跡は可能でも、形を変えた後にどの軸が token かを全 Block で定める広い変更になる。§3 の固定軸を採る。
- 特定の Head への組み込みや実験は別の関心。Body 単独で検査できる。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | Body は依存順に Branch の出力を保持し、指定した名前で取り出す | [Branch 実行](../../src/core/base/src/nn_impl.cpp#L1515)、[連結](../design/130_neural_networks.jp.md#L105) | 済み |
| P2 | 過去の判断 | Branch 側がマスクを運び、Block が扱いを宣言する | [ADR 0111](../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md)、[実行](../../src/core/base/src/nn_impl.cpp#L1166) | 済み |
| P3 | 事実 | 連結は負の軸を末尾から数え、バッチ軸を拒否する | [連結仕様](../design/130_neural_networks.jp.md#L105)、[軸の検査](../../src/core/base/src/nn_impl.cpp#L1423) | 対象外 |
| P4 | 既存部品の働き | 構築時に [B=1 のゼロ入力](../../src/core/base/src/nn_impl.cpp#L2722) で Body を実行する。ClsExtract は先頭を読む | [構築](../../src/core/base/src/nn_impl.cpp#L2742)、[先頭の取得](../../src/core/base/src/nn_modules.cpp#L3206) | 対象外 |
| P5 | 既存部品の働き | 差し替え用のマスクにも先頭追加を反映している | [適用](../../src/core/base/src/nn_impl.cpp#L1171)、[テスト](../../src/core/base/src/nn_test.cpp#L6114) | 対象外 |
| P6 | 事実 | Permute は軸順を変える。マスク処理は移動先を追跡しない | [Permute](../../src/core/base/src/nn_modules.cpp#L891)、[マスク処理](../../src/core/base/src/nn_impl.cpp#L1177) | 対象外 |
| P7 | 事実 | マスクを使う注意・集約と先頭追加には 3 次元の検査がある。Reshape はバッチ軸を残す | [検査](../../src/core/base/src/nn_impl.cpp#L1178)、[変形](../../src/core/base/src/nn_modules.cpp#L921) | 対象外 |
| P8 | 事実 | embed.dim は単一の数、reshape.dims は形状、permute.dims は軸順 | [Embedding・Reshape](../../apps/runner/config/nn.txt#L70)、[Permute](../../apps/runner/config/nn.txt#L326) | 対象外 |
| P9 | 既存部品の働き | マスクの扱いは 5 種類で範囲を持たない。宣言の上書きは nn_modules.cpp で GetTokenMaskHandling を検索して 15 件 | [宣言](../../src/core/base/include/anet/nn_head.hpp#L108)、[上書き例](../../src/core/base/src/nn_modules.cpp#L599) | 対象外 |
| P10 | 事実 | Block での差し替えはマスクを使うか集約する場合に限る | [差し替え検査](../../src/core/base/src/nn_impl.cpp#L1758) | 対象外 |
| P11 | 事実 | FP32 の値と勾配を相対 1e-5、絶対 1e-6 で比較する先例がある | [NN テスト](../../src/core/base/src/nn_test.cpp#L4601) | 対象外 |

## 3. 確定事項

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | Slice を使う Branch にだけ切り出しを適用する。軸数・順序・型・デバイスを保ち、元の出力を変更しない | P1 の同じ出力を全体用と部分用に使える |
| D2 | `slice.dim`、`slice.start`、`slice.length` をすべて必須とする。負の軸を許し、バッチ軸を拒否する | P3 の軸表現にそろえ、P8 の異なる意味の値を個別に上書きできる |
| D3 | 0 始まり、終端を含まない連続範囲とし、空も許す。構築時に §4 の検査を行う | D1 で長さ 0 や 1 でも軸が残る。P4 により後続の不成立も構築中に分かる |
| D4 | マスク使用時は先頭 2 軸をバッチと token に固定し、2 次元以上を許す。既存 Block の検査は緩めない | P6・P7。ID の段階でも特徴を分割した後でも対応が決まる |
| D5 | Branch 入り口のマスクに先頭追加と切り出しを通過順に適用し、集約で終了する。後続の差し替えにも適用する | P2・P5。追加と切り出しでは順序によって残る位置が異なる |
| D6 | `GetTokenMaskHandling` は `TokenMaskRule` を返し、既存の扱いか範囲を伴う `TokenMaskSlice` を一度に宣言する | P9・D5。切り出しだけ宣言して範囲を返し忘れる組を作れない |
| D7 | 診断と比較は §4・§6 に従う | P10・P11。差し替えの誤りと範囲の誤りを区別する |

## 4. 設定と利用

`encoded` が [B,32,64] を返す例。全体を使う別の Branch は引き続き `encoded` を bind できる。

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

適用する各 Slice に次を上から順に当て、最初の不成立で構築を止める。実行時に形が変わる場合も実入力に対して同じ範囲を要求する。

1. 3 キーとも符号付き 64 ビットの整数。欠落、空、端数、小数表記、数字の後ろの余分な文字、範囲外はエラー。既定値や省略を表す数は設けない。
2. 入力の次元数を R とし、`−R ≤ dim < R` を外れたら拒否する。負なら R を足す。結果が 0 なら拒否する。R が 2 未満のとき有効な軸はない。
3. 指定軸の長さ S に対し、`0 ≤ start ≤ S` かつ `0 ≤ length ≤ S − start`。和の桁あふれで通さない。S が 0 なら両方 0 のみ有効。
4. §5 のマスク条件を満たせば、出力形状は指定軸だけを length とした形。出力の位置 i は入力の start + i に対応する。勾配はその位置に戻り、ほかの経路の勾配と加算する。

エラーには Branch・Block、完全な設定キー、指定値か欠落、原因を含める。判明した入力形状と対象軸長も添える。マスク不一致は元のキー、期待と実際の形状も示す。範囲の丸めや空の別値への置換はしない。空の後に先頭を読む構成は後続側のエラーになる。

## 5. 実装契約

Slice はデータと同じ指定を Branch に伝える。現在の入力の次元数で軸を判定する。マスクがあれば [B,N] とデータ [B,N,...] の B と N の一致を切り出し前に要求する。正規化後の軸が 1 なら同じ範囲をマスクにも適用し、それ以外ならマスクを保持する。マスクがなければデータだけに適用する。

後続 Block が `token_mask_key` で差し替える場合も、指定するのは Branch 入り口の並び。Branch 自身の指定が無い場合も、通った各 Slice の入力との対応を切る前に確かめ、ClsAppend の有効な先頭追加も含めて順に反映する。差し替えはその呼び出しに限る。集約でそれまでの並びと変換は終わる。Slice 自身への差し替えは P10 により拒否。未宣言 Block の警告、未使用マスクの判定、集約後の扱いは維持し、Slice は注意や集約によるマスクの利用には数えない。

Permute で token を動かしたら Slice の前に軸 1 へ戻す。同じ長さの軸同士の誤りは形状では検出できず、並びは設定者が保証する。[既存の出力規則](../design/130_neural_networks.jp.md#L283) に従い、Branch に指定したマスクが集約で終わらなければ、切り出し後の並びを `part/token_mask` のような名前で公開する。別の Branch からはその名前を明示して使う。通常の実行と準備済みの実行で規則を共用する。

### クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場 |
|---|---|---|---|
| SliceModule | 新規 | データを切り出し、マスクに必要な指定を宣言する | NN・nn_modules |
| SliceModuleFactory | 新規 | 有効な整数指定を読み、Slice を生成する | NN・nn_modules |
| TokenMaskSlice、TokenMaskRule | 新規 | 切り出し指定と、Block が宣言できる扱いを表す | NN・nn_head（公開） |
| LinearModule、FlattenModule、EmbeddingModule、DropoutModule、ReLUModule、GELUModule、SiLUModule、TanhModule、MishModule、LeakyReLUModule、LayerNormModule、TransformerEncoderModule、GlobalAveragePooling1DModule、ClsTokenAppendModule、ClsTokenExtractModule | 変更 | 従来のマスクの扱いを新しい戻り値で宣言する | NN・nn_modules |
| NetworkModule | 変更 | マスクの扱いを範囲も含めて答える | NN・nn_head（公開） |
| NetworkStruct、NetworkBranch、NetworkBodyBuilder、TokenMaskSource | 変更 | 宣言に基づき順序と形状を保ち、差し替え・使用の検査を行う | NN・nn_impl |

### 移行対象と順序

[基底の宣言](../../src/core/base/include/anet/nn_head.hpp#L172) と P9 の全上書きの戻り値を一括移行し、既存の答えは維持する。[実行](../../src/core/base/src/nn_impl.cpp#L1166)、[集約判定](../../src/core/base/src/nn_impl.cpp#L1355)、[差し替え](../../src/core/base/src/nn_impl.cpp#L1765)、[警告](../../src/core/base/src/nn_impl.cpp#L1957) も同時に移す。旧宣言の互換層は設けない。登録は引き続き内部。実装時に [拡張点の表](../design/010_framework_overview.jp.md#L165) と [NN 設計](../design/130_neural_networks.jp.md#L105) の宣言、設定例、軸、マスクを更新する。テストは [nn_test.cpp](../../src/core/base/src/nn_test.cpp#L6114) に追加。現用の配布設定・サンプルの変更は不要。既存の重み、過去の記録はそのまま使う。

同じ NN の登録・実行に触れる [プーリング](0088_nn_adaptive_max_pool_10rfd.md)、[Block 計測](0135_nn_block_metrics_10rfd.md)、[射影分離](0165_nn_head_projection_separation_10rfd.md) や [RFD0234 の Dueling 直接入力](0234_dueling_body_outputs_10rfd.md) とは順不同。先に入った変更を含め宣言と呼び出しを再検索し、後から入る側で全上書きと §6 を再確認する。途中で重なる場合は完結した変更の境で取り込み、同じ確認をやり直す。単独で一括実装できる。

## 6. 受入

実行時の検査は CPU で B=2、入力 `x[b,i,j] = 10000b + 100i + j` の FP32 を基本とする。切り出し値・形状・型・マスクは完全一致、勾配の比較は相対 1e-5、絶対 1e-6。非有限値は不合格。

| 項番 | 検査と合格条件 |
|---|---|
| A1 | §4 の encoded は検査では入力 x をそのまま渡す Branch とする。構築時にテスト用の Head Factory で受けた portion は [1,8,64]、whole は [1,32,64] で全値ゼロ（P4）。実行時は portion が [2,8,64] で x の位置 4〜11、whole が [2,32,64] で x の全値に一致。次の分岐順の検査も通る |
| A2 | 軸 1 と −2 で開始・長さを (0,1)、(24,8)、(0,32)、(4,0)、(32,0) とし、各形状と全値が該当範囲に一致。空をもう一度 (0,0) で切れる。空を ClsExtract に渡す構成は構築に失敗する |
| A3 | 各キーの欠落・空・小数・文字混在・64 ビット超過、軸 0、−3、3、−4、開始 −1、33、長さ −1、開始 25 で長さ 8、開始 1 で最大整数の長さを個別に試す。構築に失敗し §4 の診断が出る |
| A4 | [2,32,64] を [2,64,32] に入れ替え、最終軸を (4,8) で切り、軸を戻し [2,512] に変形。元の位置順で平坦化した値と一致。別途、軸 1 で (0,4) と (4,28) の出力を連結し元の全値と一致 |
| A5 | 部分の全要素の和から逆伝播し、元の位置 4〜11 は 1、ほかは 0。全体の和も加えると各々 2 と 1。空の和からは全位置 0 |
| A6 | [B,32] の整数 ID と [B,32,8,8] で軸 1 を開始 4、長さ 8 で切る。有効位置 4・7・11 のマスクを `part/token_mask` で取り出し、[B,8] の位置 0・3・7 だけが真で、別 Branch のマスクとしても一致し、長さ 0 なら [B,0]。集約後と差し替えだけの場合はこの公開名の参照を拒否。特徴軸だけ切ると [B,32] のまま全値一致。型を保ち、負の軸も同じ結果 |
| A7 | 入り口の有効位置を 1 と 4 とし、ClsAppend → Slice(1,0,4) → Slice(1,1,2) では [偽,真]。逆に Slice(1,0,4) → ClsAppend なら [真,偽,真,偽,偽]。Branch 指定と後続 Block だけの差し替えの両方を検査し、異なる差し替え後も次の Block で元のマスクに戻る。集約後に前の変換が残らない |
| A8 | マスクの B または N の不一致を、切った後の長さが一致する場合も含め構築時に拒否。後続だけの差し替えでも拒否。Slice 自身のキー指定を拒否。軸移動後は N 不一致を検出し、元に戻せば A6 の結果になる。既存の注意・集約・先頭追加の 3 次元検査、未宣言の警告と P5 のテストが通る |
| A9 | A1 の実行時出力と A7 を通常と準備済みの実行で比較し出力一致。テスト用のマスク読み取り Block か既存の集約の出力で真偽を識別する。既存の NN テストを通し、§5 の設計文書が設定例と範囲・マスクの規則を含む |

A1 の分岐順の検査では、同じ encoded を読む part と、入力をそのまま返す全体用 Branch full を用意する。テストから [NetworkBranch::Execute](../../src/core/base/src/nn_impl.hpp#L214) を呼び、encoded の後に part → full と full → part の 2 通りで実行する。各回で元の x から準備し直し、part は上記の portion、full と encoded は上記の whole に一致することを確認する。

## 7. issue の対応表

| ID | 題 | area | 現在の根拠 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261220-11a089](../management/issues/issue-20261220-11a089.md) | NN の Branch でテンソルの指定範囲を切り出せない | 315_nn | [Block 登録](../../src/core/base/src/nn_modules.cpp#L3531)、[Branch](../../src/core/base/src/nn_impl.cpp#L1515) | D1〜D7 | A1〜A9 |

## 8. グリルの材料

開発者の発言（2026-12-20）。元の分岐と部分を両方使う。長さ 0 も許し、マスク使用時は軸 1 に固定する。AI の正の長さ限定案と軸移動を自動追跡する案は採らなかった。範囲を一つの設定にまとめる案では各値の上書きができない。宣言と範囲を別の関数に分ける案では両者の整合検査が必要になる。

公開ヘッダの宣言案。既存の列挙と範囲のいずれかで扱いを表す。

```cpp
namespace anet::nn {
    /// データの軸、開始位置、長さ。負の軸は入力に対して解釈する。
    struct TokenMaskSlice { int64_t dim, start, length; };
    using TokenMaskRule = std::variant<TokenMaskHandling, TokenMaskSlice>;
    class NetworkModule : public torch::nn::Module, public NetworkModuleExecutor {
    public:
        /// Block が宣言するマスクの扱い。既定は未宣言。
        virtual TokenMaskRule GetTokenMaskHandling() const { return TokenMaskHandling::kUndeclared; }
        // 他のメンバーは省略
    };
}
```

## 9. 未決事項

なし。
