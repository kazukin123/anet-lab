# anet-stats summary (2026-12-09, HEAD 2b0d8f9d)

期間: 2026-12-03 〜 2026-12-09 (前回 digest: 2026-12-02)

## 期間の活動
- 稼働日 7、コミット 27、Run 起動 40、連続稼働 45 週
- コード 追加 3,233 / 削除 475(うちテスト 追加 1,790)、docs 追加 2,873 / 削除 260、config 追加 214 / 削除 37
- 主種別 feat、主 Topic #3 030_機能追加、コード変更コミットの docs 同時更新 8/9
- RFD: 着手済み 13 本、未着手 56 本、未コミット 109 件(+1,166/-316)

## テスト充足(C++)
- 全体 test/prod 0.92、被テスト(直接) 91/168、被テスト(間接込み) 163/168
- 年代(境界 2026-05-30): 以前ファイル 63/63 被テスト、以後 100/105、以前に書かれた行の割合 34%
- 薄いカテゴリ: 313 プロファイリング 0.07、319 GUI 共通基盤 0.08、314 テンソル処理 0.30
- 未テスト上位: src/core/base/src/config_impl.cpp(590行,post)、src/core/base/include/anet/diag.hpp(74行,post)、src/core/base/src/rl_impl.hpp(16行,post)、src/core/base/src/diag.cpp(26行,post)、src/core/base/src/config_impl.hpp(20行,post)

## insight flags
- [good] 直近 4 週のテスト投資率 1.22 は厚い
- [watch] 設定キーが 4 週で +521(現在 4332)
- [watch] 対応中・調査中・中断中の RFD が 13 本(WIP 多め)
- [good] 45 週連続で稼働
- [info] 期間中の bulk 除外 120,819 行: reports/survey/class_design_principles_survey_2026-12-09.md(2,148), docs/experiments/default-dqn/atari/config/run_20261205-062838_115_mz_r1k_sail_s2.txt(1,741), docs/experiments/default-dqn/atari/config/run_20261204-211637_118_mz_r1k_sail_memlbtd_s1.txt(1,731)

## 参考
- TODO/FIXME 72(4 週前 72)、本版の課題 195
- 直近の完了週: 2026-11-09週: 稼働 7日 / コード +8,188 -1,008 / Run 25, 2026-11-16週: 稼働 7日 / コード +20,903 -6,320 / Run 37, 2026-11-23週: 稼働 7日 / コード +14,251 -4,283 / Run 34, 2026-11-30週: 稼働 7日 / コード +12,544 -6,334 / Run 67
