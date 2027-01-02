# 上位エピソード記憶の受入

[RFD0201](../../../../../docs/memo/0201_top_episode_memory_sil_lower_bound_10rfd.md) の受入6（経験の一致）、15（速度）、16（指標）、18（ログ照合）の再実行手順。リポジトリ直下の PowerShell で実行する。Python 3.10 以上、ビルド済み Runner、AtariSmoke-01 と DropMerge-01 の workspace、実 ROM が要る。設定・Run ごとのログ・測定値は Run ディレクトリと `.scratch/rfd0201/` に残る。

## 機能とログ

Debug の `anet-core-base-test`、`anet-algo-dqn-test`、`anet-env-atari-test`、`anet-env-dropmerge-test`、`AnetRLRunner-gui-test` をビルドする。順に `[rfd0201][replay_buffer]`、`[dqn][top_episode]`、`[atari][rom][log]`、`[dropmerge]`、`[log_panel][rfd0201]` を実行する。Atari のテストには Breakout・Pong・Asterix を置いたディレクトリを `ATARI_ROM_DIR` で指定する。ROM を使ったテストの skip は合格に数えない。

Release Runner をビルド後、次で16 lane の実 Run を2本起動し、全採用ログに対応する環境・番号の終端行が1件ずつあるか、各 lane が1から連続するか、保持状態の4指標が出たかを確認する。

```powershell
.\.venv\Scripts\python.exe src/core/base/testdata/rfd0201/acceptance.py smoke (Get-Date -Format yyyyMMddHHmmss)
```

## 速度

基準コミット `d9ad2136cef9ccee01b93ffcddada76d9914d570` の Release Runner をビルドし、その実行体を実装後の Runner と同じ `apps/runner/bin/Release` 内へ `AnetRLRunner-rfd0201-d9ad2136.exe` の名前で保存する。別パスのビルド済み実行体は `--baseline` で指定できる。両版で同じビルド設定・依存DLL・GPUを使い、裏の学習Runを止めてから測定する。

```powershell
.\.venv\Scripts\python.exe src/core/base/testdata/rfd0201/acceptance.py performance (Get-Date -Format yyyyMMddHHmmss)
```

変更前、無効、下限有効を交互に3巡する。全条件の速度、各有効 Run の枠・入れ替え・活動率、最初の有効 Run の残り6指標を検査する。再実行で既存の Run を上書きすると比較元を失うため、ラベルが重なると停止する。初回の実測値は[設計216](../../../../../docs/design/216_top_episode_memory.jp.md#breakout-の速度測定)にある。
