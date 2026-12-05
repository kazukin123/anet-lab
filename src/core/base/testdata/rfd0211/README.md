# RFD0211 の特性値

NN、scaler、DropMerge に RFD0211 の製品変更を入れる直前に採取した比較用の値。実行体は RFD0210 の変更を含む Debug ビルド。

- `network-*.json` は CPU の2 branch、2個の Noisy Linear と spectral 系の重み、整数 buffer に対する値。DOT と列挙順、train forward、診断、soft update と hard copy の直後の型・形・値を持つ。
- `scaler-*.json` は3種類の報酬 scaler と2種類の観測正規化について、更新と参照を交互に呼んだ結果と clip 比率を持つ。
- `dropmerge-*.json` は固定 seed・固定行動列で4方式各200 step。各 step の観測と aux の全 Tensor、scalar の鍵、報酬、done・truncated を照合する。

Tensor は型・形・device と連続 CPU 表現の全バイトに対する FNV-1a 64 bit の値を記録する。DropMerge は step ごとの記録を JSON の鍵順で直列化し、その指紋を1個ずつ保存する。NaN を許す scalar は文字列 `NaN` にする。

リポジトリのルートから `out/test/Debug/anet-core-base-test.exe "[rfd0211]"` と `out/test/Debug/anet-env-dropmerge-test.exe "[rfd0211]"` で比較する。基準を取り直すときは比較元の製品コードでテストを作り、空の作業用ディレクトリを `ANET_RFD0211_CAPTURE_DIR` で指定する。記録先に同名のファイルがある場合はエラーになる。
