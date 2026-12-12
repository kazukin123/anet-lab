# 作業ノート: 分布型の価値学習の Atari の公開成績

分布型の価値学習（QR-DQN・IQN・FQF など）の論文が報告した Atari の点を、比べた条件とともに記録する。

## 2026-12-11 FQF の Atari の成績と Atari-5

確かめ方: FQF（Yang ら、NeurIPS 2019、[arXiv 1911.02140](https://arxiv.org/abs/1911.02140)）は、arXiv の PDF（v3）の §4・§5 と付録（表 2〜4）を読んだ。Atari-5（Aitchison・Sweetser・Hutter、ICML 2023、[arXiv 2210.02019](https://arxiv.org/abs/2210.02019)）は、arXiv の HTML（v1）を §1 から §8 の始めまで読んだ（付録は読めていない）。開発者が、FQF は Montezuma's Revenge で、また Atari 全般・Atari-5 でどうかを尋ねたのを受けて調べた。

- FQF の比べ方（§4）: Dopamine の上に実装し、比べた IQN も Dopamine の実装（論文は IQN の原典よりやや低いと書く）。Surround と Defender を除く 55 ゲーム、200M フレーム、評価は 30 no-op。学習の ε は 0.01、評価は ε 0.001 で 0.125M フレーム。各手法 3 seed。ハイパーパラメータは IQN にそろえ、τ は 32 本。
- FQF の付け足し（付録の表 2 と本文）: τ を状態ごとに出す fraction proposal network を足す。その学習率は 2.5e-9（RMSProp）で、IQN の部分の学習率 5e-5 よりずっと小さい。この network の勾配は畳み込みの層へ戻さない。初めは QR-DQN と同じ一様な区切りになるように初期化する。
- 55 ゲームの集計（表 1、3 seed の平均、人間の点を 100% とする）: 平均と中央値は、FQF が 1426%・272%、IQN が 1112%・218%、Rainbow が 1213%・227%、QR-DQN が 902%・193%。人間を超えたゲームの数は FQF 44、IQN 39、Rainbow 42。
- ゲームごとの点（付録の表 4、1 seed、30 no-op）: Montezuma's Revenge は DQN・Prioritized Dueling・QR-DQN・IQN・FQF の全部が 0.0（人間 4753.3）。Atari-5 の 5 ゲームは次のとおり（QR-DQN・IQN・FQF の順）。表 4 に Rainbow の列は無い。
  - Battle Zone: 39268.0・42244.0・87928.6
  - Double Dunk: 21.9・5.6・22.9
  - Name This Game: 21890.0・22682.0・16989.4
  - Phoenix: 16585.0・56599.0・174077.5
  - Q*bert: 572510.0・25750.0・27524.4
- τ の本数を変えた比べ（付録の表 3、6 ゲームの平均、3 seed）: N 8・32・64 で、IQN が 60.2・91.5・64.4%、FQF が 83.2・124.6・69.5%。論文は、N が大きいと学んだ区切りと乱数の区切りの差が小さくなると書く。
- 論文が書く限界（§4・§5）: 同じ設定で IQN よりおよそ 20% 遅く、τ の本数を増やすとさらに遅くなる（IQN は τ の本数で速さが変わらない）。fraction proposal network の収束は保証できない。sticky actions の評価の結果は、付録で会議のあとに足すと書き、v3 には無い。
- 探索について（§5）: 人間の点に届かなかったゲームの多くは、Montezuma's Revenge や Venture のように探索の方策を要するもので、分布型の学習と探索の手法を組み合わせる方向を挙げる。Montezuma's Revenge について、ほかの記述は無い。
- Atari-5 の 5 ゲーム（§1 の図 1、§5.2 の表 2）: Battle Zone、Double Dunk、Name This Game、Phoenix、Q*bert。この 5 ゲームの点から 57 ゲームの中央値を推定し、論文はおおむね 10% 以内に収まると書く。データは主に paperswithcode から集めた 62 の手法（40 ゲーム未満の手法を除いた）。
- Atari-5 の論文と FQF: 読んだ範囲（§1〜§8 の始め、表 2〜5）に FQF は出てこない。付録の手法の一覧は読めていない（未確認）。表 3 の、57 ゲームの中央値と Atari-5 の推定値は、IQN が 237 と 215、Rainbow が 227 と 225 だった。探索の難しいゲームの集まりからゲームを選んでも、中央値の推定は悪かったと書く（§5.1）。Montezuma's Revenge の名前は、読んだ範囲には出てこない。

見つからなかったこと: FQF を RND などの探索の手法と組み合わせて Montezuma's Revenge で測った報告と、sticky actions の条件で FQF を IQN と比べた結果は、今回読んだ範囲には無かった。Atari-5 の 5 ゲームの FQF の点から推定した中央値も、論文には無い（表 4 の 1 seed の点から計算はできる）。
