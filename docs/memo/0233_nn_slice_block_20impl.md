# NN Slice 実装メモ
## 概要
[RFD0233](0233_nn_slice_block_10rfd.md) の連続範囲を Branch ごとに切り出す。3 キーは必須。
## 主な変更
- nn_modules.cpp で厳密な整数読み取り、軸と範囲の検査、narrow、登録を行う。
- nn_head.hpp の GetTokenMaskHandling と全上書きの戻り値を TokenMaskRule に一括移行。nn_impl.cpp で各 Slice の入力形状と先頭追加の順を記録し、差し替えにも適用する。集約で破棄する。
- nn_test.cpp、設計 010・130、課題 11a089 と派生一覧を更新する。
- nn_impl.hpp の ModuleContext に Branch 名を渡す。SliceModuleFactory が設定を読むときに完全キーを含む診断文を作り、SliceModule が所有する。TokenMaskSlice の description は Module の生存中だけ参照する。汎用の Builder は Slice のキーを読まない。
- 共通の数値読み取りは既存設定との互換性のためカンマを除く。今回の 3 キーに限って符号と十進数字だけを許すので、文字列からの変換に from_chars を使う。既存設定の許容範囲を変えず、別の利用箇所がない厳密モードの共通 API 追加も避ける。
## テスト
- Public interface / surface は NetworkBuilder、Branch 実行、通常と準備済みの Forward、3 設定キーと診断。CPU で比較する。
- 優先 behavior は A1（全体と部分）、A2（境界）、A3（拒否）、A4（変形・連結）、A5（勾配）、A6（マスク公開）、A7（差し替え順）、A8（不一致拒否）、A9（両実行の一致と既存 NN）。
- TDD 順序は基本の切り出し失敗、Slice 登録と範囲検査、基本の成功とマスク失敗、マスク実装、整数 ID の失敗、入力修正、全件再確認。最初の正常系で narrow を呼ぶための事前条件として整数と範囲を一緒に検査し、拒否のテストを後から足した。当初予定した拒否単独の RED は実施していない。
## 検証
```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test --parallel 4'
out/test/Debug/anet-core-base-test.exe "[nn]" --rng-seed 233
.venv/Scripts/python.exe reports/tools/wiki_support.py maps
```

2026-12-20、基準 bc70274c。上記 Debug ビルドとテストの標準出力・エラーは .scratch/233- で始まる .build と .test に保存し、終了値と末尾、失敗箇所を確認した。

- フィルタ `[rfd0233]` の red で未登録、mask-red で分岐・範囲・勾配の 4 件成功とマスクの長さ不一致を再現。範囲検査は最初の Slice と同時に実装し、不正設定を後から回帰検査した。
- green は NN 178 件中 1 件失敗。整数 ID が入力整形で float になるためテストの bind を obs(raw) にした。final は Debug ビルド成功、NN 178 件・2,480 検査成功。RFD §6 の分岐順、空・負軸と境界、診断、軸交換・変形・連結、勾配、2〜4 次元のマスク、先頭追加と差し替え・集約、通常と準備済み実行を含む。既存の入力整形は変えていない。

- maps は終了値 0。docs/management/issues/INDEX.md と docs/wiki/concepts/framework/315_nn.md の課題区画を対応中に更新した（.scratch/233-maps.log）。

- 初回レビューで両者が指摘した、切った後の長さ 8 と同じマスクの拒否を Branch・差し替えの双方で検査した。診断の出所、借用、コメント、テストの関数名・定数・登録、計画と派生一覧を見直した。上記 Debug ビルドと NN 178 件、2,482 検査が成功（.scratch/233-review.build と .scratch/233-review.test）。

## 前提
|判断|根拠|
|---|---|
|負の軸を許しバッチは禁止。空も許す。|RFD §4。長さは残りと比較する。|
|マスクは先頭 2 軸に固定。差し替えは呼び出し限定。|ADR 0111 と NetworkStruct の共通実行経路。|
|配布設定、重み、Head、軸追跡、実験は対象外。|既存構成は Slice を使わない。新しい用語や ADR は不要。|

## 完了報告

- Slice の登録とマスク処理、テスト、設計 010・130 の日本語版、課題と一覧を更新。判定後の maps も終了値 0。課題 11a089 は対応中・残件無し。追加の未決、見送り、未実施の受入検査はなし。
- Codex は差し戻し、OK、OK。Claude は差し戻し、差し戻し、OK。2 回目の指摘で診断文の内容・所有者・参照期間を設計 130 に追記した。両者が公開宣言と設計、単票と派生一覧の一致を確認した。
- 原文は .scratch/rfd0233/ の review-20261220-1201、1210、1213 の各 -impl.md と -impl-claude.md。Claude はサブスク枠で、3 回の表示額の単純合計は約 5.95 USD。差分、LF、BOM、重複文字列の検査も通過。
