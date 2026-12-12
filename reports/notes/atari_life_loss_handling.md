# 作業ノート: Atari の学習で命を失うことの扱い

Atari の学習で、命を失ったことを学習にどう使うか（エピソードを終える、負の報酬を与える、使わない）の事例を記録する。

## 2026-12-09 命を失うことの扱いの事例

確かめ方: 原典の本文を読んだ。Go-Explore は arXiv の PDF を文字に起こして Supplementary Information を、Machado らは ar5iv の HTML の §3.1 を読んだ。Montezuma's Revenge で「命を失ったら負の報酬を与え、エピソードは続ける」案が開発者から出たのを受けて、web を 2 回検索して調べた。

- Go-Explore（Ecoffet ら、Nature 2021、[arXiv 2004.12919](https://arxiv.org/abs/2004.12919)）の Supplementary Information の、ALE の Montezuma's Revenge の不具合を述べる段落（Infrastructure の段落の直前）: ALE の Montezuma's Revenge には、最後の命のときに次の面へ進めない不具合があり、元のゲームには無い動きだと書く。方策で探索する形（policy-based Go-Explore）は、命を失っても罰が無いので、危険を越えるためや部屋の入口へ早く戻るために命を捨てることを覚えた。そのため宝の部屋に命を残さずに着くことが多く、先へ進めなかった。この形に限って、最初に命を失った時点でエピソードを終えた（論文は、ゲームを簡単にせずに不具合を避ける手当てと書く）。命を失ったときに負の報酬を与える形は使っていない。
- Machado ら（JAIR 2018、Revisiting the Arcade Learning Environment、[arXiv 1709.06009](https://arxiv.org/abs/1709.06009)）の §3.1 の Episode termination の段落: Mnih ら（2015）は学習で命を失うとエピソードを終えたが、Bellemare ら（2016b）はそれが成績を下げうると報告した。ゲーム固有の情報を減らすことと、命の信号で終える効用が疑わしいことから、終端には game over の信号だけを使うよう勧める。命を失ったときに負の報酬を与える形は、読んだ範囲（§3.1〜§7.4 の本文）では論じていない。
- Dopamine の Montezuma の公開設定は `terminal_on_life_loss = False` である（[montezuma_published_scores_survey_2026-11-27.md](../survey/montezuma_published_scores_survey_2026-11-27.md)、§2.3）。

見つからなかったこと: Montezuma's Revenge で、エピソードを続けたまま命を失ったときに負の報酬を与え、与えない形と比べた報告は、今回の検索では見つからなかった。Bologna 大学の学位論文（Beretta、[PDF](https://amslaurea.unibo.it/17531/1/beretta_davide_tesi.pdf)）が、命ごとのエピソードと学習中の負の報酬を Montezuma's Revenge で扱うと検索結果の要約にあったが、本文は読んでいない（未確認）。
