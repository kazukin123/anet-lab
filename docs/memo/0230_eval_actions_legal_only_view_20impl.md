# Evaluation Actions の Legal Only 実装メモ

## 概要

[RFD0230](0230_eval_actions_legal_only_view_10rfd.md) に従い、評価時の Q と同じ局面の合法な行動を既定で表示する。全行動にも切り替えられる。

## 主な変更

- EvalActionPanel.hpp / .cpp で通知の経験の観測から lane 0 の合法手を保存する。Live と Trace で同じ行の組を表・ヒートマップ・クリックに使う。組が変わったときだけ行を作り直し、色は差分を更新する。
- Legal Only ではハイライトする非合法行を表示しても範囲と平均の計算から除く。外すと全行を数え、非合法行の背景に灰色を16%重ねる。ハイライトを優先する。
- 設計160とガイド020の日英版を §7.4 に合わせる。課題 6f14c1 と派生一覧を更新する。

## テスト

EvalActionPanel_test.cpp と RunnerFrame_test.cpp に追加する。各項目で失敗を確認してから最小限の実装で通し、次へ進む。

1. ApplyData から表の見出し・切り替え・色・クリック後の強制までを CartPole の画面で通す（受入7）。
2. PlanQValueRows の全組と異常入力を確認する（受入2）。
3. ComputeQValueHeatMap の16設定で抽出済み入力との一致、例外行、空、未指定、異常入力を確認する（受入3）。
4. ReadQValueLegalActions の2 lane で時点・非ゼロ・欠落・形と行数の検査を確認する（受入4）。CreateData に接続する。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target AnetRLRunner-gui-test'
ctest --preset x64-Debug --output-on-failure --output-log .scratch/rfd0230/ctest.log -j 3
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe --out .scratch/rfd0230/default.txt
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe '[rfd0230]' --out .scratch/rfd0230/final.txt
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe '[eval_action_width]' --rng-seed 2761074890 --out .scratch/rfd0230/eval_action_width.txt
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe '[eval_action_toggle]' --rng-seed 2761074890 --out .scratch/rfd0230/eval_action_toggle.txt
```

GUI 試験は Runner と同じ出力先で既定と [rfd0230] を実行する。文書4箇所を照合する。受入6は人が LunarLander で無効表示・4行と4帯・行動2の強制を確認する。

## 前提

未決なし。既定はオン、mask なしでは無効で全行表示。切り替えで範囲を初期化する。dock 高さは全行動基準。次の局面への強制、Trace の列、学習、設定、Runner の API は変えない。

## 検証結果（2026-12-18）

ログの場所は `.scratch/rfd0230/`。次はリポジトリのルートから実行した。

- 受入1（Debug）で上記の全体と GUI のビルドが成功した（full.log、green4.log）。全体のビルドは共有 DLL のコピーだけで、CTest 対象に再コンパイルはなかった。
- CTest は DQN を含む11本すべて成功（817.31秒、ctest.log）。
- `apps/runner/bin/Debug/AnetRLRunner-gui-test.exe --out .scratch/rfd0230/default.txt` は通常環境で47/48。Logs の折り返し位置の3検査が失敗した（seed 2761074890、[課題61ad60](../management/issues/issue-20261111-61ad60.md)、[RFD0113](0113_runner_per_monitor_dpi_10rfd.md) §2）。このテストプロセスだけ `$env:__COMPAT_LAYER='HIGHDPIAWARE'` とし、同じ実行体に `--rng-seed 2761074890 --out .scratch/rfd0230/dpi.txt` を指定すると48/48（1,563項目）。通常環境での全件成功は未達。Logs と manifest は変更していない。
- 同じ GUI 実行体の `'[rfd0230]'` で4件636項目が成功（green4.txt）。`'[eval_action_width],[eval_action_toggle]'` は2件58項目が成功（layout.txt）。
- 受入7（画面）は legal の未定義で失敗後、表の行・背景・高さ・強制を25項目確認（red7.log、gui7detail.txt）。受入2（行）は先の GUI 試験とリンクが重なったため再実行し、範囲外を拒否しない失敗を確認後、全30項目成功（red2retry.txt、green2.txt）。
- 受入3（ヒートマップ）は rows の未定義で失敗後、16設定576項目成功（red3.log、green3.txt）。受入4（観測）は関数未定義で失敗後、2 lane で行動前の観測を選ぶこと、欠落、列数・行数・型の異常を確認（red4.log、green4.txt）。観測は CPU 上にあり、連続にした先頭行を値で保持する。Trace は従来どおりデータ全体をコピーする。
- 受入5（文書）はガイド020 §5.1・§6.2、設計160 §2.1・§7.1 を照合。日英の見出し階層・表の行数・コードブロック数が一致し、英語版の相対リンク94件の実在を確認。用語集の追加なし。
- 受入6（LunarLander）は人による確認が指定されているため未実施。既定幅で操作行の右端が隠れるときは pane を広げる。
- 自己点検で実装レビュー観点の全項目を適用範囲に照らした。LF・BOM・差分の空白と規約の検索を確認。TrainEvent は基底クラスと派生クラスのメンバを一緒に指定するため位置順で初期化した。新しい設定・公開ライブラリ API・ADR はない。

## レビューの経過

- 修正後の再検証は Debug 全体と GUI のビルドが成功（full-connected.log、connected.log）。対象5件642項目（connected.txt）、幅23項目・切り替え35項目（eval_action_width.txt、eval_action_toggle.txt）成功。既定は seed 2761074890 で48/49、同じ Logs のみ失敗（default-connected.txt）。高 DPI 対応を指定した場合は49/49（dpi-connected.txt）。CTest の11本に関わるコードは再検証前後で変わらない。

- 表の再構築は、描画1回につき行動の組が変われば1回、変わらなければ0回。Debug の CartPole で1行と2行を交互に100回、ApplyData と Update を続けて呼ぶと、全行動へ戻る際の列幅計算とヒートマップ加工を含め平均490.324マイクロ秒（measured.txt の Update us per redraw）。仮に毎秒60描画で毎回組が変わると約29.4ミリ秒/秒。遅延実行のペイントは含まず、多数の行動への外挿はできない。計測用ループは外した。

- 初回は Codex が計画 OK・実装差し戻し、Claude が両方差し戻し。Codex の指摘を受け、幅1、合法な Q が 0.7 だけの入力で、次回まで範囲が非有限になることを確認（redsingle.txt）。分散の丸め誤差に対して平方根の前で下限を0にした。
- 両者の指摘から行選択と表の更新の説明、期待値の共通化、文の区切りと wiki 110・324 の実装状況を修正。Codex の指摘から診断に観測キー定数を使い、Claude の指摘から検証コマンド・課題記録を補った。
- Claude の BatchState への指示付き初期化の提案は見送った。src/core/base/include/anet/rl.hpp の487〜505行にユーザー定義のコンストラクタがあり、集成体ではないため。
- 追加の幅と切り替えの試験をまとめて実行したところ、seed 2761074890 で異常終了した（layout-final.txt、layout-retry1.txt、layout-retry2.txt）。cdb で BuildRows の行動名参照時に Runner 未接続、名前0件、表示2件と確認（cdb.log、locals.log）。RunnerApp は OnExit で exiting_ が真になり、同じプロセスの再起動では構築完了を処理せず、run_initialized_ も前回のままになる。[RFD0110](done/0110_runner_main_pane_dynamic_centre_10rfd.md) §1.1 の20に従い、RunnerApp を起動する試験は1件ずつ別プロセスで検証する。パネルは行動名を参照できる接続後に描き、接続後の件数不一致は診断する。RunnerApp の再起動仕様や既存試験は変更しない。

## 完了報告

- EvalActionPanel に Legal Only を追加。テスト2ファイル、ガイド020・設計160の日英版、課題6f14c1、wiki 110・324 と一覧を更新した。
- 2往復目で Codex・Claude とも計画・実装 OK。原文は `.scratch/rfd0230/review-20261218-1804-{codex,claude}.md` と同1818。Claude の表示額の合計は約4.67 USD 相当（サブスク）。再確認で単一の Q、行の再構築、文書と記録の修正を確認。Claude が実行できなかった機械検査6・7・62・72は実装側と Codex が確認した。
- 未決と新たな起票候補はなし。受入1の通常環境での全件成功は既存の Logs の失敗で未達。受入6の LunarLander は人の確認待ち。
