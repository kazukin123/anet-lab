# anet-stats summary (2026-12-25, HEAD 1e9e3ad5)

期間: 2026-12-17 〜 2026-12-25 (前回 digest: 2026-12-16)

## 期間の活動
- 稼働日 5、コミット 24、Run 起動 0、連続稼働 47 週
- コード 追加 4,611 / 削除 1,050(うちテスト 追加 3,134)、docs 追加 2,704 / 削除 108、config 追加 115 / 削除 109
- 主種別 docs、主 Topic #7 311_開発プロセス/開発ツール/テスト基盤、コード変更コミットの docs 同時更新 9/9
- RFD: 着手済み 13 本、未着手 57 本、未コミット 13 件(+815/-111)

## テスト充足(C++)
- 全体 test/prod 0.98、被テスト(直接) 91/166、被テスト(間接込み) 161/166
- 年代(境界 2026-05-30): 以前ファイル 58/58 被テスト、以後 103/108、以前に書かれた行の割合 33%
- 薄いカテゴリ: 313 プロファイリング 0.07、319 GUI 共通基盤 0.08、314 テンソル処理 0.34
- 未テスト上位: src/core/base/src/config_impl.cpp(590行,post)、src/core/base/include/anet/diag.hpp(74行,post)、src/core/base/src/rl_impl.hpp(16行,post)、src/core/base/src/diag.cpp(26行,post)、src/core/base/src/config_impl.hpp(20行,post)

## insight flags
- [good] 直近 4 週のテスト投資率 1.06 は厚い
- [watch] 設定キーが 4 週で +407(現在 4373)
- [watch] 対応中・調査中・中断中の RFD が 13 本(WIP 多め)
- [good] 47 週連続で稼働
- [info] 期間中の bulk 除外 399 行: src/core/base/testdata/rfd0228/replay-1.txt(170), src/core/base/testdata/rfd0228/replay-2.txt(170), src/core/base/testdata/rfd0228/README.md(13)

## 参考
- TODO/FIXME 72(4 週前 72)、本版の課題 236
- 直近の完了週: 2026-11-23週: 稼働 7日 / コード +14,251 -4,283 / Run 34, 2026-11-30週: 稼働 7日 / コード +12,544 -6,334 / Run 67, 2026-12-07週: 稼働 6日 / コード +6,400 -2,013 / Run 37, 2026-12-14週: 稼働 6日 / コード +6,420 -1,166 / Run 0
