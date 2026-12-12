---
name: anet-prepare-commit-stage
description: Run anet-prepare-commit and stage the resulting scope without asking again. Use only when the user invokes $anet-prepare-commit-stage or /anet-prepare-commit-stage, optionally with files to add or exclude. Never commit or push.
disable-model-invocation: true
---

# ANET Prepare Commit Stage

[anet-prepare-commit](../anet-prepare-commit/SKILL.md) を、「対象を整理してステージする」が選ばれたものとして進める入口。手順の正本は同スキルで、ここには写さない。

1. 同スキルの `SKILL.md` の全体を読み、その禁止事項と手順に従う。
2. 「ステージ」の節では、この起動を「対象を整理してステージする」の選択として扱う。コミット情報を示したら、ステージするかを聞かずに「ステージの実行」へ進む。
3. 引数があれば、対象の追加・除外や分割方法の指定として扱う。

この起動で省くのは、ステージするかの確認だけである。

- 解決の候補があれば、同スキルのとおり先に聞く。答えを処理したら、ステージまで続ける。
- プランモードでは、同スキルのとおり、ステージを計画にして承認を受けてから実行する。
- 了承は、この起動で整理した対象に限る。あとから増えた変更は、改めて頼まれるまでステージしない。
