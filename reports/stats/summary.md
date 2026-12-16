# anet-stats summary (2026-12-16, HEAD d9f13809)

期間: 2026-12-10 〜 2026-12-16 (前回 digest: 2026-12-09)

## 期間の活動
- 稼働日 5、コミット 42、Run 起動 25、連続稼働 46 週
- コード 追加 8,080 / 削除 2,118(うちテスト 追加 5,011)、docs 追加 6,810 / 削除 1,612、config 追加 175 / 削除 118
- 主種別 docs、主 Topic #20 324_AGENT個別実装 > DQN系列、コード変更コミットの docs 同時更新 12/13
- RFD: 着手済み 12 本、未着手 56 本、未コミット 16 件(+740/-26)

## テスト充足(C++)
- 全体 test/prod 0.96、被テスト(直接) 91/166、被テスト(間接込み) 161/166
- 年代(境界 2026-05-30): 以前ファイル 59/59 被テスト、以後 102/107、以前に書かれた行の割合 33%
- 薄いカテゴリ: 313 プロファイリング 0.07、319 GUI 共通基盤 0.08、314 テンソル処理 0.32
- 未テスト上位: src/core/base/src/config_impl.cpp(590行,post)、src/core/base/include/anet/diag.hpp(74行,post)、src/core/base/src/rl_impl.hpp(16行,post)、src/core/base/src/diag.cpp(26行,post)、src/core/base/src/config_impl.hpp(20行,post)

## insight flags
- [good] 直近 4 週のテスト投資率 1.01 は厚い
- [watch] 設定キーが 4 週で +438(現在 4369)
- [watch] 対応中・調査中・中断中の RFD が 12 本(WIP 多め)
- [good] 46 週連続で稼働
- [info] 期間中の bulk 除外 82,120 行: reports/stats/stats.json(3,670), docs/experiments/default-dqn/atari/config/run_20261206-184344_121_mz_fresh_mg_s1.txt(1,887), docs/experiments/default-dqn/atari/config/run_20261205-204944_119_mz_memfresh_s1.txt(1,886)

## 参考
- TODO/FIXME 72(4 週前 72)、本版の課題 206
- 直近の完了週: 2026-11-16週: 稼働 7日 / コード +20,903 -6,320 / Run 37, 2026-11-23週: 稼働 7日 / コード +14,251 -4,283 / Run 34, 2026-11-30週: 稼働 7日 / コード +12,544 -6,334 / Run 67, 2026-12-07週: 稼働 6日 / コード +6,400 -2,013 / Run 37
