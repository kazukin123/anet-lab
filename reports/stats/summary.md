# anet-stats summary (2026-12-02, HEAD 711ef736)

期間: 2026-11-24 〜 2026-12-02 (前回 digest: 2026-11-23)

## 期間の活動
- 稼働日 9、コミット 82、Run 起動 62、連続稼働 44 週
- コード 追加 17,408 / 削除 7,141(うちテスト 追加 6,900)、docs 追加 13,258 / 削除 1,971、config 追加 305 / 削除 18
- 主種別 feat、主 Topic #7 311_開発プロセス/開発ツール/テスト基盤、コード変更コミットの docs 同時更新 12/17
- RFD: 着手済み 10 本、未着手 59 本、未コミット 65 件(+1,299/-294)

## テスト充足(C++)
- 全体 test/prod 0.90、被テスト(直接) 89/168、被テスト(間接込み) 161/168
- 年代(境界 2026-05-30): 以前ファイル 61/63 被テスト、以後 100/105、以前に書かれた行の割合 35%
- 薄いカテゴリ: 319 GUI 共通基盤 0.07、313 プロファイリング 0.07、325 AGENT個別実装 MuZero系列 0.26
- 未テスト上位: src/algo/muzero/src/muzero_based_agent.cpp(1144行,pre)、src/core/base/src/config_impl.cpp(590行,post)、src/algo/muzero/src/muzero_based_agent.hpp(257行,pre)、src/core/base/include/anet/diag.hpp(74行,post)、src/core/base/src/rl_impl.hpp(16行,post)

## insight flags
- [good] 直近 4 週のテスト投資率 1.49 は厚い
- [watch] 設定キーが 4 週で +482(現在 4133)
- [watch] 対応中・調査中・中断中の RFD が 10 本(WIP 多め)
- [good] 44 週連続で稼働
- [info] 未テストで最大は src/algo/muzero/src/muzero_based_agent.cpp(1144 行、pre)
- [info] 期間中の bulk 除外 83,639 行: docs/experiments/default-dqn/atari/config/run_20261130-104718_mz_burda_sillb_s1.txt(1,687), docs/experiments/default-dqn/atari/config/run_20261130-164434_mz_burda_sillb_s2.txt(1,687), docs/experiments/default-dqn/atari/config/run_20261129-034955_mz_noclip_r1k_s2.txt(1,665)

## 参考
- TODO/FIXME 72(4 週前 72)、本版の課題 193
- 直近の完了週: 2026-11-02週: 稼働 7日 / コード +7,130 -380 / Run 93, 2026-11-09週: 稼働 7日 / コード +8,188 -1,008 / Run 25, 2026-11-16週: 稼働 7日 / コード +20,903 -6,320 / Run 37, 2026-11-23週: 稼働 7日 / コード +14,251 -4,283 / Run 34
