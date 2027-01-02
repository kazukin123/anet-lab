# Replay の保存値と抽選の比較

[RFD0228](../../../../../docs/memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md) の受入 A3（保存値・抽選）の基準値。変更前の Release で一度だけ記録した。変更後の値で更新しない。

- replay-1.txt は報酬 1 成分、replay-2.txt は 2 成分。各 4 lane、容量は lane ごとに 8、3-step、40 回の Push を使う。
- 最初の 160 行は Push ごとに lane 0 から 3 までの保存値。残りは一様抽選と PER の各 5 回。列の順は [テスト](../../src/replay_buffer_test.cpp) の ReplaySnapshotExtractor と抽選結果の読み出しに従う。整数と抽選キーは完全一致、保存値・抽選時の重み・収益の浮動小数は絶対誤差 1e-5 以内を求める。末尾に余分な値があっても失敗する。
- リポジトリ直下で Release ビルド後に下記を実行する。各回の単独 lane との比較、不正な入力を拒否した後の保存値も検査する。

```powershell
out/test/Release/anet-core-base-test.exe '[rfd0228][replay_buffer]'
```

[実装記録](../../../../../docs/memo/0228_batched_row_writes_for_many_observation_keys_20impl.md) にビルドと比較結果を記載した。
