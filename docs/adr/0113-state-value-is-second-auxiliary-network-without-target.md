# 状態価値は、target を持たない 2 つ目の補助 Network で出す

Q と別に実際の報酬から学ぶ状態価値（[RFD0235](../memo/0235_state_value_network_10rfd.md)）は、Q の Network の Head にすると、足す前の重みを読めず、勾配のクリップも Q と分け合って Q の更新を変えてしまう。**skip と同じく、Q の Network が公開した特徴を受け取る補助の Network に置き、専用の optimizer で更新し、target の複製は持たせない**ことにした。skip の補助が target を持つのは target で行動する Actor のためだが（[ADR 0062](0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md)）、状態価値は bootstrap にも行動にも使わず、target の重みを読む相手がいないためである。
