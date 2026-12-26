# RFD0221 の受入検証

[受入条件](../../../../../docs/memo/0221_atari_life_loss_penalty_10rfd.md#10-受入)のうち、設定の移行（11）と Atari の実行結果（13）を確認する。以下はリポジトリルートの PowerShell で実行する。

## 7 環境の設定を比較する

Debug の `anet-core-base-test` をビルドしておく。次の手順は、着手時のコミットから設定だけを zip に取り出し、同じ exe で当時と現在の設定を解決する。採取先は実行ごとに新しく作る。

```powershell
$dir = Join-Path (New-Item -ItemType Directory -Force -Path .scratch) ("rfd0221-snapshot-" + (Get-Date -Format "yyyyMMdd-HHmmssfff"))
New-Item -ItemType Directory -Path $dir | Out-Null
git archive --format=zip --output="$dir/before.zip" eca9ed68 apps/runner/config
Expand-Archive -LiteralPath "$dir/before.zip" -DestinationPath "$dir/base"
$env:ANET_RFD0093_CONFIG_ROOT = "$dir/base/apps/runner/config"
$env:ANET_RFD0093_OUTPUT = "$dir/before"
out/test/Debug/anet-core-base-test.exe '[rfd0093-config-snapshot]'
$env:ANET_RFD0093_CONFIG_ROOT = (Resolve-Path apps/runner/config).Path
$env:ANET_RFD0093_OUTPUT = "$dir/after"
out/test/Debug/anet-core-base-test.exe '[rfd0093-config-snapshot]'
Remove-Item Env:ANET_RFD0093_CONFIG_ROOT, Env:ANET_RFD0093_OUTPUT
.venv/Scripts/python.exe src/core/base/testdata/rfd0221/compare_config.py "$dir/before" "$dir/after"
```

比較は7環境の全キーと文字列値を対象とする。許された変更は RFD §7.2 の改名、§7.5 の8本のグラフと5本の記録、Evaluation Trace の既定列320の削除。既定列には `life_loss_count` と `since_reward_steps` を含めない。差があると環境・キー・期待値・実際の値を表示して終了コード1を返す。別の変更が混在する場合は、移行前に同じテストをもう一度実行する。入力にはその時点の作業ツリーの `apps/runner/config`、出力には未使用のディレクトリを指定する。移行後に、その出力と `after` を比較すれば、今回の変更による差を確認できる。

## 既定の Breakout Run

Release の `AnetRLRunner`、GPU と Breakout の ROM を用意する。ROM の置き場所は [Atari 環境の設計](../../../../../docs/design/220_atari_env.jp.md) に従う。起動スクリプトは既定の学習・評価条件を引き継ぎ、Life 報酬と検証用の Run 名・保存先を指定する。

```powershell
.venv/Scripts/python.exe src/core/base/testdata/rfd0221/run_default.py
```

Run は `.scratch/rfd0221/runs/` の末尾が `_tmp_rfd0221_default` のフォルダに作られる。Run のログで、学習側のゲーム終了と `run.eval.[eval]: session end`、`run.eval.[greedy]: session end` がそろったら、その Runner を閉じる。2 つの任意列を画面でも確認するときは、RFD §7.5 の設定例を起動時に指定して Evaluation Trace を開く。終了後に次を実行する。

```powershell
$run = Get-ChildItem -Directory .scratch/rfd0221/runs -Filter '*_tmp_rfd0221_default' | Sort-Object Name -Descending | Select-Object -First 1
.venv/Scripts/python.exe src/core/base/testdata/rfd0221/check_run.py $run.FullName
```

`check_run.py` は学習・eval・greedy の実効設定、指定5系列の有限点、ゲーム記録の定義、評価の終了、学習ゲーム、ログのエラーと報酬の未読警告を確認する。短時間で同じ出力経路を調べる場合にも、Run のフォルダを指定して使える。短縮構成での実測値と既定構成との差は[実装記録](../../../../../docs/memo/0221_atari_life_loss_penalty_20impl.md)にある。
