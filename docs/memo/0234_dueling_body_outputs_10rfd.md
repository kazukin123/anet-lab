# RFD0234　Dueling Head で Body が出力した V・A を直接合成する

> 2026-12-20 起票。グリルで決定。診断と検査の細部は推奨案を採用。
> 起点は [課題 6925e7　Dueling Head で Body が出力した V・A を直接利用できない](../management/issues/issue-20261220-6925e7.md)。

## 1. 問題とゴール

Body の複数の Branch が最終 Linear と行動順の組み立てまで済ませても、現行の Dueling Head はこれを特徴量として再び射影する。通常の DQN と QR-DQN で、完成した状態価値 V と行動別のアドバンテージ A を明示した場合は、そのまま合成して起点の課題を解消する。既存の特徴入力を既定とする。

成功は §6 の固定値と勾配が一致し、直接入力の Head の学習パラメータと追加の射影がともにゼロで、保存・再読込、特徴入力と IQN の回帰がすべて通ること。成績の改善は要件に含めない。

### 非ゴールと退けた案

- Head の構成を設定ファイルに公開する案は、Body の公開名と二重に指定できてしまう。組み合わせの選択は実装側で完結する（[ADR 0112](../adr/0112-dueling-head-selects-finished-values-by-body-output-keys.md)）。
- IQN は τ を混ぜる特徴の契約が異なる。直接入力は今回求められておらず、既存の IQN を保つ。skip 用 Head や他の Agent の入力を変える必要もない。
- 過去の特徴入力の重みを新方式の Body へ自動移植する案は採らない。行動順や最終層の配置は Body ごとに異なり、一意に移せない。同じ従来構造への読み込みは必須。
- Branch の組み立て方と学習規則の変更は別の関心。完成値を返せる任意の Body で使え、範囲切り出しや特定の実験に依存しない。重み減衰については §8。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | 現行の特徴入力は V と A の各 Linear を通る | [通常の射影](../../src/algo/dqn/src/dqn_heads.cpp#L427)、[合成](../../src/algo/dqn/src/dqn_heads.cpp#L448) | 済み |
| P2 | 既存部品の働き | QR は行動軸で合成し分位点軸で平均する | [QR](../../src/algo/dqn/src/dqn_heads.cpp#L682) | 済み |
| P3 | 既存部品の働き | 分位点の方式と Dueling の有無で Factory を選ぶ | [Agent](../../src/algo/dqn/src/default_dqn_agent.cpp#L708)、[Assembler](../../src/algo/dqn/src/dqn_assembler.cpp#L264) | 済み |
| P4 | 過去の判断 | 価値の分解では合成 Head に外的・内的の 2 系統がある。特徴を共有しても射影は独立する | [ADR 0074](../adr/0074-intrinsic-value-head-lives-in-primary-network-as-composite-head.md)、[専用入力](../design/214_value_decomposition.jp.md#L29)、[構築](../../src/algo/dqn/src/dqn_heads.cpp#L145) | 対象外 |
| P5 | 既存部品の働き | Dueling は特徴の組が両方あれば使い、片側なら拒否し、両方なければ features を使う | [通常](../../src/algo/dqn/src/dqn_heads.cpp#L524)、[QR](../../src/algo/dqn/src/dqn_heads.cpp#L788) | 対象外 |
| P6 | 過去の判断 | 方式専用の設定は方式ごとに置く。使わない既知の値も検証する | [ADR 0092](../adr/0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md)、[ADR 0091](../adr/0091-config-keys-idle-under-chosen-mode-or-intended-pause-are-range-checked-not-notified.md) | 対象外 |
| P7 | 事実 | Factory はダミー出力を受け取れる。入力幅が 1 と行動数でも P1 の射影が成立する | [NetworkBuilder](../../src/core/base/src/nn_impl.cpp#L2742)、[幅の取得](../../src/algo/dqn/src/dqn_heads.cpp#L528) | 対象外 |
| P8 | 事実 | Network は Head へ FP32 で渡し、衝突しない Body 出力は元の型でも返す | [RunForward](../../src/core/base/src/nn_impl.cpp#L2051) | 対象外 |
| P9 | 事実 | 共通設定に初期化と Noisy 無効時の sigma0 がある | [内的](../../apps/runner/config/agent.txt#L15)、[外的](../../apps/runner/config/agent.txt#L209)、[検査](../../src/core/base/src/nn_modules.cpp#L218) | 対象外 |
| P10 | 事実 | features と分岐した特徴を併記する設定がある | [Atari](../../apps/runner/config/Atari.txt#L1327) | 対象外 |
| P11 | 既存部品の働き | Dueling 無効時は features を射影する。通常の Body 実行では使わない Branch も走る | [通常](../../src/algo/dqn/src/dqn_heads.cpp#L397)、[QR](../../src/algo/dqn/src/dqn_heads.cpp#L632)、[全 Branch](../../src/core/base/src/nn_impl.cpp#L1515) | 対象外 |
| P12 | 事実 | split の内的更新で重み減衰の対象となるのは内的 Head。外的更新で勾配が未定義の重みは FusedAdamW が飛ばす | [更新](../../src/algo/dqn/src/dqn_learner.cpp#L3163)、[グループ](../../src/algo/dqn/src/dqn_learner.cpp#L923)、[勾配処理](../../src/algo/dqn/src/dqn_learner.cpp#L1242)、[更新対象](../../src/core/base/src/nn_util.cpp#L275) | 対象外 |
| P13 | 守る線 | Head は実装で生成し、同じ Body で Dueling を切り替える | 開発者の発言（2026-12-20）§9 | 対象外 |
| P14 | 事実 | 分位点数は QR で 1 より大きい。数値・勾配の比較に相対 1e-5、絶対 1e-6 の先例がある | [設定](../../src/algo/dqn/src/default_dqn_agent.hpp#L796)、[テスト](../../src/core/base/src/nn_test.cpp#L4601) | 対象外 |

## 3. 確定事項

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | Assembler は既存設定から Head の種類を選び、Factory は Body の公開名で入力を決める。新しい Agent 設定は加えない | P3・P6・P7・P13。形状からは入力の意図が分からない |
| D2 | `dueling_value` と `dueling_advantage` を通常・QR 共通の直接入力名とする。内的専用には `intrinsic_` を付ける | P4・P8。既存の補助出力と名前が衝突せず、出力の型を保てる |
| D3 | 直接入力の Head は射影も学習パラメータも持たず、§4 の式で合成する。補助出力は中心化前の値を保つ | P1・P2。行動順と最終値を保持する |
| D4 | 価値の分解では各 Head が独立に選ぶ。直接入力を使う側があれば専用入力を要求する | P4・D3。完成値を両方で共有すると同じ Q を返してしまう |
| D5 | 完成値と features の併記を許す。Dueling 無効時は features を使う。完成値と分岐した特徴の混在は同じ Head 内で拒否する | P5・P10・P11・P13。Body の配線を保ったまま切り替えられる |
| D6 | §4 の検証を構築時に行う。直接入力で有効な Head の Noisy 射影を拒否し、休眠中の初期化と sigma0 も検証する | P6・P9。射影を要求したまま黙って捨てることを防ぐ |
| D7 | 既存の特徴入力と IQN の経路、保存した重み、補助出力の意味を維持する | P1・P2・P5。既存の学習を同じ構造で再開できる |
| D8 | 最終 Linear を含む Body の重みは従来の Body と同じ更新・計測対象とする | P12。専用 Branch 全般の更新規則は §8 で扱う |
| D9 | §6 の判定で単一行動の Q からも逆伝播を検査する | P14・D3。全行動の和では中心化した A の勾配が相殺される |

## 4. 利用者向け仕様

例は Body に `value_final`、`adv_final`、`common` がある場合。共通の特徴は切り替え用で、直接合成だけなら省ける。

```ini
DefaultDQNAgent : quantile_mode = none
DefaultDQNAgent : head.use_dueling = true
DefaultDQNAgent.net.body : output.[dueling_value] = value_final
DefaultDQNAgent.net.body : output.[dueling_advantage] = adv_final
DefaultDQNAgent.net.body : output.[features] = common
```

### 4.1 形状と出力

B は実際のバッチ数、K は環境の行動数、N は `qr.num_quantiles`。V と A は Body 出力時点で定義済みの浮動小数点テンソルとし、同じ B と行動順を前提とする。行動順は Body が保証する。形状から行動の入れ替わりは検出できない。一般の Network での FP32 変換は P8 に従う。

| quantile_mode | V | A | 直接入力の Head が返す全出力 |
|---|---|---|---|
| none | [B,1] | [B,K] | `v` は V、`a` は A、`q` は [B,K] |
| qr | [B,1,N] | [B,K,N] | `v_dist` は V、`a_dist` は A、`q_dist` は [B,K,N]、`q` は [B,K] |

どちらも `V + (A − mean_action(A))`。軸 1 の全 K 行動について平均し、合法手による除外はしない。QR は各分位点ごとに合成してから軸 2 の平均を `q` にする。K=1 のとき Q は V。価値の分解では従来どおり各出力名に `extrinsic_` または `intrinsic_` が付き、両者の結合は既存の [DQN の処理](../design/214_value_decomposition.jp.md#L44) が行う。

### 4.2 構築時の判定

既存の設定検証を先に通す。`quantile_mode` は none、qr、iqn、各 `use_dueling` と `projection.noisy.enabled` は真偽値。QR の N は 2 以上の整数。`intrinsic.value_mode` は combined または decomposed、内的の入力は shared または dedicated。設定値の空・型違い・未知の列挙値・値域違反は既存の設定規則に従って拒否する。IQN は新しい公開名を直接入力として解釈せず、既存の特徴入力と検査を通す。以下は通常・QR に適用する。

単一 Head と外的 Head は接頭辞なしの組を使う。`intrinsic.value_mode=decomposed` では、内的 Head の `intrinsic.value.head.input_mode=dedicated` で内的専用の名前から接頭辞を取り、同じ規則を適用する。分解しないときは接頭辞なしの組だけを判定する。内的専用名を出しても内的 Head は生成しない。

分解時は以下のうち該当する 1 行を使う。shared の拒否条件は、入力の取り出しと下表の検査より先に判定し、該当すれば専用入力が必要な理由を示して停止する。

- dedicated では外的は接頭辞なし、内的は専用名だけを判定する。外的だけ、内的だけ、両方の直接合成を許す。
- shared では [従来の受け渡し](../../src/algo/dqn/src/dqn_heads.cpp#L30) と同様に両 Head とも接頭辞なしの全公開名を判定に使う。内的専用の直接入力名が一つでもあれば拒否する。接頭辞なしの完成値が揃い、外的・内的の少なくとも一方で Dueling が有効なら D4 により拒否する。どちらも無効なら両 Head が features を射影する。組の欠落・混在・形状の検査は下表に従う。

各対象 Head で次を上から順に当て、最初に該当した行で決める。内的専用の `features` も元の名前は `intrinsic_features`。各 Head の `use_dueling` と射影設定は独立に読む。

| 条件 | 結果 |
|---|---|
| 直接入力名が片方だけ、または直接入力名と `value_feature`・`adv_feature` のいずれかが同居 | 構築失敗。features があっても同じ |
| 直接入力名が両方あり §4.1 の型・次元数・B・K・N・V の幅のいずれかが不正 | 構築失敗。平坦化、暗黙の軸追加、形状の拡張で補わない |
| Dueling が無効 | features を従来の Linear に渡す。欠落や不適合は失敗。完成値の計算は Body に残る |
| 両方の直接入力があり、当該 Head の Noisy 射影が有効 | 構築失敗。sigma0 が 0 でも同じ |
| 両方の直接入力がある | §4.1 で合成する。併記した features は Q の計算に使わない |
| その他 | P5 の特徴入力。分岐特徴の片方だけなら失敗し、どちらもなければ features が必須 |

直接合成で `head.init.*` は検証後に不適用。無効な射影の `noisy.sigma0` も有限かつ 0 以上を要求する。Body 自身や別 Head の Noisy 設定には波及させない。エラーは対象 Head、接頭辞を含む元の入力キー、期待と実際の形状・型または欠落、競合した完全な設定キーと指定値のうち該当するものを示す。

## 5. 実装契約と移行対象

[Head 作成](../../src/algo/dqn/src/dqn_heads.cpp#L524) と [QR の作成](../../src/algo/dqn/src/dqn_heads.cpp#L788) に直接入力を加える。[非 Dueling](../../src/algo/dqn/src/dqn_heads.cpp#L397) と QR の非 Dueling も宣言した組を検査する。[内的の名前対応](../../src/algo/dqn/src/dqn_heads.cpp#L28) と [専用入力の必須検査](../../src/algo/dqn/src/dqn_heads.cpp#L145) を同時に移す。直接入力では Head に Linear、Noisy の重み、初期化する射影を作らない。既存の特徴入力の重みの登録名・順序と形を保つ。

[通常](../../src/algo/dqn/src/dqn_heads.cpp#L462) と [QR](../../src/algo/dqn/src/dqn_heads.cpp#L707) の通常呼び出し、準備済みの実行、名前付き関数、グラフで出力名と対応する形状を保つ。グラフは [通常](../../src/algo/dqn/src/dqn_heads.cpp#L499) と [QR](../../src/algo/dqn/src/dqn_heads.cpp#L759) ともバッチ軸を除いた形で表示する。`forward`、`forward.q`、`q_values` は q、`forward.v`・`v_values` と `forward.a`・`a_values` は各方式の V・A、QR の `forward.dist`・`distributions` は q_dist を返す。合成 Head の [名前付き関数](../../src/algo/dqn/src/dqn_heads.cpp#L105) は従来の対応範囲と両側の出力を保持する。

### クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場 |
|---|---|---|---|
| DirectDuelingHead | 新規 | 通常と QR の完成値を合成し、補助出力と名前付き関数を提供する | DQN・dqn_heads |
| DuelingHeadFactory、QuantileDuelingHeadFactory | 変更 | 入力方式を決め、検証して対応する Head を生成する | DQN・dqn_heads |
| LinearHeadFactory、QuantileHeadFactory | 変更 | 併記された直接入力を検査し従来の特徴射影を作る | DQN・dqn_heads |
| DecomposedHeadFactory、DecomposedHead | 変更 | 両側の入力を分けて検証し、構築時と実行時に同じ名前で渡す | DQN・dqn_heads |

DQN 固有の名前は [ADR 0079](../adr/0079-agents-live-in-per-family-libraries-outside-core-and-head-authoring-parts-are-public.md) に従い DQN 内に置く。既存の Assembler と Agent の選択、汎用 NN の公開 API はそのまま。`src` の C++ と `apps/runner/config` の txt で `dueling_value` と `dueling_advantage` の既存利用は検索時点で 0 件。配布設定・サンプルの一括変更、過去の記録の変更、互換層は不要。実装時に [DQN 設計](../design/200_dqn_agents.jp.md)、[価値の分解](../design/214_value_decomposition.jp.md#L29)、[NN の Head 入力](../design/130_neural_networks.jp.md#L320) に対応範囲と例を記す。

[射影分離](0165_nn_head_projection_separation_10rfd.md)、[Noisy の重み](0166_noisynet_effective_weight_spectral_norm_10rfd.md)、[DQN 整理](0212_dqn_actor_learner_replay_refactors_10rfd.md) と順不同。先に入った側の射影・入力・保存の現行経路を基準に、後から入る側で §6 を再実施する。途中で重なれば完結した変更の境で取り込み、登録名と検証先を取り直す。[RFD0233 の Slice](0233_nn_slice_block_10rfd.md) とも順不同で、一括実装できる。

## 6. 受入

[dqn_assembler_test.cpp](../../src/algo/dqn/src/dqn_assembler_test.cpp) と [dqn_network_integration_test.cpp](../../src/algo/dqn/src/dqn_network_integration_test.cpp#L358) で検査する。CPU、固定 FP32、相対誤差 1e-5、絶対誤差 1e-6、非有限値は不合格。キー集合・形状・登録名は完全一致。

| 項番 | 検査と合格条件 |
|---|---|
| A1 | 通常で V=[[2],[−1]]、A=[[1,3,8],[6,0,3]]。q は [[−1,1,6],[2,−4,−1]]、v と a は元の値。§4.1 の全キーと形を確認。別に K=1 で q=V、A の勾配は 0 |
| A2 | QR で V=[[[2,4]]]、A=[[[1,2],[3,8],[8,5]]]。q_dist は [[[−1,1],[1,7],[6,4]]]、q は [[0,4,5]]。v_dist と a_dist は元の値。分位点別の行動平均と全キー・形状を確認 |
| A3 | A1・A2 の先頭行動の q を 1 行目だけ逆伝播。通常の V 勾配は 1、A は (2/3,−1/3,−1/3)、他の行は 0。QR は分位点ごとに各々の半分。さらに Body の両最終 Linear に非ゼロの勾配が届く固定非ゼロ入力で確認 |
| A4 | 通常・QR の直接入力で Head の学習パラメータ、登録した Linear、Noisy の重みが各 0。Body の最終重みは存在。§5 の全関数と通常・準備済みの結果は A1・A2 の該当値と一致。グラフでは通常の q・v・a が [3]・[1]・[3]、QR の q・q_dist・v_dist・a_dist が [3]・[3,2]・[1,2]・[3,2] |
| A5 | 同じ Body に features と完成値を併記。非 Dueling の特徴の Linear を全重み 0、全バイアス 9 に固定し、use_dueling 真で A1・A2、偽で全 Q が 9。真では features だけを変えても Q は不変、偽では完成値だけを変えても不変。偽で features がなければ構築失敗 |
| A6 | 両方式と有効・無効の各々で片側欠落を両方向、各分岐特徴との混在、V 幅 2、K 違い、B 違い、軸不足・余分、整数入力、QR の N 違い・平坦な A を個別に拒否。直接合成で Noisy 有効、無効でも負・非有限の sigma0 と不正な初期化を拒否。§4.2 の診断を確認。共通設定の正常値で成功 |
| A7 | 分解時の dedicated で外的のみ・内的のみ・両側の直接入力を通常・QR で比較。異なる V を与えて対応する接頭辞付きの Q と全補助出力が各単独結果に一致。両側の Dueling を個別に切り替えて features の使用を検査。内的専用キーで直接入力と特徴の混在・片側欠落・不正形状、内的の直接合成で Noisy 有効も各々拒否。shared で接頭辞なしの完成値と features を併記し、外的のみ有効・内的のみ有効・両方有効は拒否、両方無効は両側で features の射影値と一致。shared で内的専用の完成値の指定は拒否。共有特徴だけの場合は従来どおり成功 |
| A8 | 通常・QR の単独と分解で Body の最終重みを含めて保存し、別初期値の同構造へ再読込。全登録重みと §4.1 の全出力が一致。複製・target 同期も同じ結果 |
| A9 | 変更前の特徴入力と同じ登録名、形、固定値で作った既存形式の重みを読み、既知の Linear の計算と照合。通常・QR で共通特徴、分岐特徴、両者併記、幅 1 と K の特徴でも射影が残る。片側の分岐特徴は Dueling 有効時に拒否。IQN は固定 τ で変更前の固定重みから求めた各分位点と平均に一致し、追加の公開名があっても直接合成しない |
| A10 | Body の公開名が元の型で Network 出力に残り、Head は FP32 で合成することを浮動小数点の異なる型で照合。分解した直接入力で split の専用 Branch に勾配が届き、該当 Head の勾配ノルムは 0。§5 の設計文書で出力名と切り替え例が一致 |

## 7. issue の対応表

| ID | 題 | area | 現在の根拠 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261220-6925e7](../management/issues/issue-20261220-6925e7.md) | Dueling Head で Body が出力した V・A を直接利用できない | 324_dqn | [射影](../../src/algo/dqn/src/dqn_heads.cpp#L427)、[Factory 選択](../../src/algo/dqn/src/dqn_assembler.cpp#L264) | D1〜D9 | A1〜A10 |

## 8. 未決事項と範囲外の候補

本件の設計に未決はない。以下は別の関心として切り分ける。

| 番号 | 内容 | 理由と再開条件 |
|---|---|---|
| U1 | [issue-20261220-46610e](../management/issues/issue-20261220-46610e.md)　split で内的報酬専用の Body の重みに重み減衰がかからない場合の扱い | P12。既存の専用 Branch にも関係する。外的損失から勾配が付かず、内的更新で Head にだけ減衰を掛ける条件を固定し、専用重みをどう更新するかを別途検討するときに扱う |

内的 Head の最終 Linear を Body へ移すと、`learner.intrinsic.feature_gradient=split` で上記条件に当たり得る。[外的と内的の勾配の扱い](../../src/algo/dqn/src/dqn_learner.cpp#L1242) からの判断で、効果は未測定。merge はこの 2 更新に分けない。勾配ノルムも物理的な Head に属する重みを対象とするため、直接合成する Head の値は Body の勾配の有無を示さない。

## 9. グリルの材料

開発者の発言（2026-12-20）。Body は柔軟に配線できる一方、Head は既存の設定から実装が生成する。features の併記は同じ Body で Dueling を切り替えるために許している。AI が提示した `head.projection.mode` の追加と features 併記の禁止はこの目的を損なうため退けた。既存の初期化や射影設定の配置は維持する。
