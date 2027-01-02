# Dueling Head の完成値入力 実装メモ

## 概要

[RFD0234](0234_dueling_body_outputs_10rfd.md) に従い、通常と QR の Dueling Head で Body の完成値を直接合成する。既定は特徴入力。

## 主な変更

- dqn_heads で公開名の組を検証し、射影のない DirectDuelingHead で行動平均を引く。名前付き関数、グラフ、準備済み実行も同じ出力とする。
- 非 Dueling でも組を検査し features を射影する。分解時は shared の競合を先に拒否し、dedicated の内的専用名を構築時と実行時に対応させる。
- 設計 130・200・214 に形状、切替例と分解時の条件を記す。
- dqn_assembler の戻り型を DQN 内の HeadFactoryBase に絞り、分解時にも各 Factory の完成値の扱いを判別する。dqn_learner_test から実際の split 更新を検査する。課題 6925e7 と一覧、324_dqn の課題欄を更新する。

## テスト

- Public interface / surface: DqnComponentAssembler::CreateHeadFactory、NetworkHeadFactory::CreateHead、NetworkHead::Forward、NetworkBuilder::BuildNetwork、TDLearner::UpdateFromSamples。
- 優先 behavior: A1（通常）・A2（QR）の固定値と A3（勾配）、A4（名前付き関数・準備済み実行・グラフ）、A5（切替）、A6（入力違反）、A7（分解）、A8（保存・複製・同期）、A9（旧特徴・IQN）、A10（型・split）。
- TDD 順序: 通常の Factory → Forward の固定値を最初に通し、QR、宣言の検証と分解、切替、保存と回帰、split へ進む。各挙動で失敗確認→最小実装→再検査を計画した。実行時にまとめた箇所は経過に記す。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 4 --target anet-algo-dqn-test'
out/test/Debug/anet-algo-dqn-test.exe "[rfd0234]" --rng-seed 234
out/test/Debug/anet-algo-dqn-test.exe --rng-seed 234
out/test/Debug/anet-algo-dqn-test.exe "[rfd0234],[rfd0121],*Dueling*" --rng-seed 234
```

## 前提

- ADR 0112 に従い dueling_value と dueling_advantage の公開名で選ぶ。行動順は Body が保証し、QR の最終軸は分位点。
- Agent 設定、IQN、skip、既存の射影登録順は維持する。課題 46610e の split の重み減衰は対象外。ユーザー判断の未決なし。

## 経過

2026-12-20。基準 6d5d6c89。通常、QR の順に features 欠落で失敗し、直接合成を加えて固定値・勾配が一致した。入力検査と分解のテストは同時に追加した。検査が通り抜けることと intrinsic_features 欠落を確認し、各 Factory の検査と専用入力の対応を追加した。ログは .scratch/234redtest.log、234qrtest.log、234invalidtest.log。

split テストは環境の行動数を 2 に修正。内的 TD 誤差 4.3 は clamp 上限 4 の外で勾配が消えた。クリップ無効で全重みの勾配を確認後、既定設定で内的目標を −2 にして再検証した。学習処理は変更していない。

初回レビューで両者から固定値と診断の検証、定数・名前・説明・宣言順の指摘を受けた。Codex は共有特徴だけの場合の検査と初期化・設定読込を、Claude は計画の書式と既存テスト記録も指摘。入力違反・分解・保存のテストは同じビルドで失敗を確認し、切替・旧形式・名前付き関数・型は実装後の回帰検査として追加した。

2 回目は両者とも実装を承認。計画は Codex が承認し、Claude が初回と再提出時の結果を区別できるようにすることを求めた。

## 検証結果

### 初回提出版

初回提出版の Debug ビルドと絞り込みに成功（9 件、796 検査、.scratch/234check.log と .scratch/234checktest.log）。通常・QR の固定値、勾配、名前付き関数、グラフ、設定違反、専用・共有入力、保存と同期、旧形式と IQN、CPU BF16、split 更新を確認。旧形式はテスト内で既存登録名の Linear を保存して再現した。IQN は固定した τ に対応する Head 入力を直接与えた。配布設定と bat は変更していない。

初回提出版の全 DQN テストは 459 件、204,897 検査に成功（.scratch/234all.log）。全体テスト中に再リンクが LNK1168 で止まったが、終了後に同じ Debug ビルドが成功した。

### 再提出版（現行）

再提出版は通常の 2 行と QR の固定値で名前付き関数・グラフ・準備済み実行を照合。診断・共有特徴を含め 9 件 818 検査に成功（.scratch/234relinktest.log）。既存の価値分解・Dueling も含む上記の最後のコマンドは 42 件 16,522 検査に成功（.scratch/234reg.log）。再提出版で全体は再実行していない。差分、LF、BOM、重複文字列、禁止語、ADR と共有契約を再点検。重複候補は設定キーだけだった。

## 完了報告

- 通常・QR の完成値の直接合成を実装。DQN の Head、Assembler、テスト 3 件のファイル、設計 130・200・214、課題と一覧を更新。
- 実装は 2 回目、計画は結果の整理を経て 3 回目に Codex・Claude とも OK。原文は .scratch/rfd0234/ に保存。
- 課題 6925e7 は残件無し。新規・既存への追記・この場で直す・見送り推奨の候補と、判断待ちはいずれもなし。重み減衰は既存の別課題 46610e で扱う。
