---
title: ReplayBuffer
page_kind: サマリ
material: "[[docs/design/150_replay_buffer.jp.md|150_replay_buffer.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/326_ppo.md|326 Agent個別実装 PPO系列]]"
  - "[[docs/wiki/concepts/methods/prioritized_replay.md|優先度付き経験再生（PER）]]"
  - "[[docs/wiki/concepts/methods/replay_ratio_lane_window.md|Replay ratioとlane窓]]"
updated: 2026-12-27
---
# ReplayBuffer

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[ReplayBuffer](../../../design/150_replay_buffer.jp.md) blob:867cd8839ad9576c47542895c979f89c0a7c71fb

## 要点

- Actor と ReplayBuffer は別々の LaneTimeTensorStore を持つ。Sample で要求した系列には長さ 1 でも stack 軸が付き、開始の印をまたぐ履歴は埋める。
- ReplayBuffer は Experience を蓄え、Learner に観測、行動、N-step 収益や終端情報を含む Sample を返す。
- フレームの束と N-step の窓は、lane とエピソード境界を考慮して作る。
- エピソード終端までの割引収益は、報酬列と割引率を欄ごとに選び、名前を付けて複数保存できる。
- 優先度付き抽選ではサンプルに重みと更新用の識別子を添え、学習後の優先度を元の項目に反映する。
- 事前取得と CUDA 転送を使う場合も、Sample のテンソルと CPU に残す識別用の情報を区別する。
- 診断用の抽選は一様・非復元や抽選履歴別の条件に対応する。通常の学習 sample と目的を区別して読む。
- 共通 ReplayBuffer を使うかは具象 Agent が決める。PPOAgent は使わず、今の方策で集めた経験を `LaneTimeTensorStore` にため、1 回の更新で使い切る。
- 上位に採用したエピソードの末尾を別の Replay にコピーする。混合時は `replay_index` と Replay ごとのキーで優先度の更新先を特定し、先読みは混合後の束に掛ける。

## 内容

### 2. 基本概念と外部contract

- Runner からの報酬は `[N]`。Replay に渡す報酬には、Agent が使う `reward_component_count` 個の成分（既定 1）の後ろに、終端までの割引収益専用の列を `episode_only_reward_count` 個追加できる（§6.1.2）。合計が 1 列なら `[N]`、複数なら `[N, 合計列数]`。追加列は n-step、窓、初期優先度、上位エピソード記憶の点数に使わない。
- Push・Sample・一様probe・履歴probeはcallerから成分ごとの現在のγの列を受け取り、builderとextractorはγを永続保持しない。Push時にはそのγで成分ごとのn-step収益を保存する。初期priorityの完成待ちentryには、同じPushで評価した成分ごとの収益とbootstrap割引率を保持する。

- Agentごとの適用範囲: DefaultDQNとRainbowは内側の`dqn::Learner`が使う。MuZeroは試作固有の`MuZeroReplayBuffer`を持ち、ImageClsはEnv/datasetからbatchを直接学び、PPOAgentは経験を`LaneTimeTensorStore`にためて1回の更新で使い切る。ReplayBufferを全Learnerの必須componentとして扱わない。

### 3. コンポーネント定義

- `ExperienceSamples` — ReplayBufferから抽出しLearnerへ渡すminibatch。
- `ReplayExperienceStorage` — lane別ring storageへObservation、Action、infoと実slotの履歴開始を保持する。未書込slotとdummy slotの履歴開始はfalse。
- `ExperienceQueueController` — laneごとの遷移からN-step targetを確定する。
- `ExperienceSampleExtractor` — indexからstack、N-step、next stateをminibatchへ組み立てる。
- `LaneTimeTensorStore` — lane一式のtensorを時間順に保持し、laneと時間を指定して読む。たまっている範囲の全体は`GetAll`で時刻×laneの形のまま、複製せずに読める。RNDのrollout補助学習とPPO系のrolloutに使う。

### 6. 処理フロー

- 成分数が2以上で窓規則が指定された場合は、構築時に成分数と窓規則の指定を示して拒否する。窓の収益を成分へ展開しない。
- Pushはn-stepの確定とは別に、各遷移の1-step reward、done／truncated、`BatchActionInfo.info["decision"]`を保持する。decisionはboolのlane列で、省略時は全laneを判断とみなす。打ち切り後のdummy slotは終端観測の保存専用であり、windowの途中には入れない。
- `ReplayBufferConfig::episode_discounted_returns` は既定で空。各欄で報酬列 `reward_column` と割引率の成分 `gamma_component` を独立に選ぶ。終端の Push が渡した γ を使い、同じ lane に残るエピソードの末尾から収益を計算する。打ち切りだけなら `include_truncated = true` の欄に限る。終端も成立した場合は終端を優先する。
- Sample の info に収益のキー（既定名 `episode_discounted_return`）と末尾に `_known` を付けた既知フラグが載る。上書きで 0 と偽に戻り、先読みした束は抽選時点の値を保つ。収益欄のある Replay では γ を受け取らない `ReplaceLane` を使えない。
- 上位エピソード記憶は採用時に既定名の収益を計算するため、記憶の全行でこの欄の既知フラグが真になる。本体にしかない欄は記憶の行で 0 と偽になる。
- `UpdatePriorities`はin-flight fetchとqueued Pushの完了を待ってからinnerへ委譲し、sampleとmutationの順序を固定する。futureは同時に最大1件であり、worker例外はfutureの`get()`または次の同期境界でcallerへ再送出する。

### 7. 設定・lifetime・エラー・性能特性

- shutdown時はprefetch workerと未完了eventを回収してからstorageを破棄する。
- 共通 ReplayBuffer は Agent の checkpoint に含まれず、再開時は空の buffer を構築する。成分別の step 報酬と収益は復元されず、成分数と再計算フラグは新しい Run の設定から決まる。
- `PrefetchingReplayBuffer`は呼出時までに受理したPushとin-flight prefetchをFIFO順でsettleしてからinnerへ委譲するが、通常prefetched batchは消費・並べ替えない。このためprobeの有無で通常sample列を変えない。
- Prefetching版は既存probeと同じFIFO待機を行い、受理済みPushとprefetchをsettleしてから委譲する。次回の通常batchは保持する。DQN の群抽出 RNG は、内側 Learner が Agent の基の seed と `replay_fit_probe` の名前から構築時に作って所有し、購読の再設定でも保持する。

### 8. テストと拡張時の確認事項

- RFD0121検証資材: 成分ごとの収益と割引、定数の保持とscheduleの再計算、初期優先度、窓拒否、1成分の同一性。
- RFD0128検証資材: 全フィールドの転送・走査・文字列化、CPU/CUDAでの未定義保持、変更前の実行体との比較。
- RFD0104検証資材: action_change・episode_endの窓、終了・dummy・ring wrap・転送の確認。
- 可変窓の判断境界・終端・truncated・stack・ring折返し・一様抽選・sampleable遅延は RFD0098検証資材 の公開 ReplayBuffer テストを使う。window を追加する実装は通常転送・prefetch・probe経路も含め、規則無しのRNGとsample列を維持する。

### その後の変更

`n_step` は 1 以上で、0 以下を指定すると ReplayBuffer の構築時に拒否される。
- sampler と `per.initial_priority.mode` の説明を、値ごとに何が起きるかの書き方へ改めた。
- 無効な行（`BatchState::active` が偽）は、その lane の遷移に数えない。打ち切りの次の観測も書かず、n-step の割引も進めない。`Push` は有効な行の `episode_start` だけを検査し、有効な行を全部検査してから書き込む。フラグが未定義なら全行が対象である（§2.1・§2.2・§7.3）。

- 有効な行を検査してから info 列を増やし、キーごとにまとめて書く。割引収益の計算後に打ち切りの終端行を書き、その位置の収益と既知フラグを戻す。
- PER の重みは `(N P)^(-β)`、一様抽選で補った行は 1。`max` と `mean` は重複行も補完行も含む最大値と平均値でそれぞれ割り、`none` は割らない。上位エピソード記憶の行との合流後には割り直さない。α の既定は共通 Replay が 0.5、DQN が 0.6。

## 主要な概念

- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [326 Agent個別実装 PPO系列](../../concepts/framework/326_ppo.md)
- [優先度付き経験再生（PER）](../../concepts/methods/prioritized_replay.md)
- [Replay ratioとlane窓](../../concepts/methods/replay_ratio_lane_window.md)
