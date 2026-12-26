# MuZero の行動・勾配・更新の前後比較

変更前と変更後の MuZero に、CPU で同じ2 lane の入力を6回渡す。各 lane の行動、各更新後の全パラメータの名前・形状と重み、勾配の有無と値を JSON に記録する。float はビット列として保存する。テストは少なくとも2回の更新と、0以外の勾配があることを検査する。

## 比較に使う実行体

変更前の MuZero のソースと、変更後のソースを用意する。変更前に検査用コードがない場合は、変更後の [固定入力テスト](../../../../algo/muzero/src/muzero_fixed_update_test.cpp) と [共通準備の宣言](../../../../algo/muzero/src/muzero_actor_test.hpp)・[共通準備の実装](../../../../algo/muzero/src/muzero_actor_test.cpp) を、変更前のツリーの同じ位置に置く。この3ファイルで実 Actor・Learner を呼ぶ。本番の MuZero と Replay は前後それぞれの版を使う。

同じ PowerShell で、各ツリーのルートを作業ディレクトリにしてビルドする。

```bash
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-algo-muzero-test --parallel 4'
```

## 記録と照合

1. 変更前のツリーのルートで、一組の記録を入れる空のディレクトリを用意する。比較し終わるまで同じ PowerShell を使い、変数を引き継ぐ。

```bash
$traceDir = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ('anet-rfd0215-' + [guid]::NewGuid().ToString('N')))
```

2. 変更前の実行体で基準を作る。保存先は新しいファイル名にする。テストは既存の記録への上書きを拒否する。

```bash
$env:ANET_RFD0215_TRACE = Join-Path $traceDir.FullName 'before.json'; .\out\test\Debug\anet-algo-muzero-test.exe '[rfd0215-equivalence]' --rng-seed 215
```

3. 変更後のツリーのルートで、同じテストを実行する。

```bash
$env:ANET_RFD0215_TRACE = Join-Path $traceDir.FullName 'after.json'; .\out\test\Debug\anet-algo-muzero-test.exe '[rfd0215-equivalence]' --rng-seed 215
```

4. 両方のテストが成功したら、記録を全バイト照合する。終了値0が一致、1が差あり、2はファイルが読めないなど比較自体のエラーを表す。

```bash
fc.exe /b (Join-Path $traceDir.FullName 'before.json') (Join-Path $traceDir.FullName 'after.json')
```

単体の回帰テストは `[rfd0215]`、通常スイートはフィルタなしで実行する。固定入力の比較は専用ファイルを出力するので、上記のフィルタを指定して実行する。GridMaze の条件と通常 Run の等価性・速さは [実装計画](../../../../../docs/memo/0215_muzero_audit_fixes_20impl.md) にある。
