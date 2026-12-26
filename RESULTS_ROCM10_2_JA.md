# MS-S1 Max：ROCm 10.2.0更新とStage 3同条件比較
2026-12-27 JST / SceneHarbour研究用

## 更新結果
- **AMD公式配布** ROCm SDK 10.2.0（core/devel/libraries/device-gfx1151を統一）、PyTorch 2.15.0+rocm10.2.0、torchvision 0.29.2、torchaudio 2.11.1。Windows x64 CPython 3.13の既存システムpip（Miniforge base）に導入。
- 実際のHIPコンポーネント表示は7.17.26434-2a0e6e6771、AMD clang 24.0.0git。ROCm SDK 10.2とHIP API内部バージョンは別々。旧7.14/7.15のpipパッケージ9件を削除、現在有効なROCm系に旧系列なし。通常のGPU行列乗算、PyTorch認識、HIPコンパイルを検証した。Windows/ドライバは変更していない。
- 旧環境の復元用バックアップを確保し、関連ソフトやNPU環境は変更していない。
- AMD公式: https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.2.0 ; https://rocm.docs.amd.com/en/latest/about/release-notes.html ; https://github.com/ROCm/TheRock

## Stage 3学習チェックポイント
- Sear Steak、全21カメラ・10秒、cam00は初期化・訓練・チェックポイント選択・剪定から完全除外。224×224、24,576点、700ステップで学習。訓練画像のみの重要度と内部品質ゲートで14,336点に剪定（41.7%削減）。未学習cam00の224×224 PSNR 22.173479dB（Stage2 20.372dB）、112×112 PSNR 23.0009998dB。
- 同一チェックポイント、同一カメラ姿勢、同一時刻、同一描画1014×1014、同一画質ゲート、同一測定コード。中央10時刻×3バッチの中央値、全時間区間は30時刻（60サンプルの1つおき）×3バッチの中央値。プレゼンテーション／I/Oは含まない。新SDKで同じHIPソースを再コンパイル直後に実行。モデルSHA256は前後一致。

## 更新直後の比較（追加最適化を入れる前）
| Variant | 旧中央FPS | 新中央FPS | 差 | 旧全区間FPS | 新全区間FPS | 品質 |
|---|---:|---:|---:|---:|---:|---|
| v5 | 223.99 | 211.66 | -5.51% | — | — | reference |
| v8 | 271.45 | 266.99 | -1.64% | 277.51 | 272.21 | PASS |
| 1em6 | 415.74 | 433.42 | +4.25% | 489.04 | 487.04 | PASS |
| 1em5 | 506.54 | 532.37 | +5.10% | 564.57 | 586.36 | PASS |
| 5em5 | 626.61 | 610.98 | -2.49% | 730.09 | 697.95 | PASS |
| 1em4 | 688.59 | 652.50 | -5.24% | 783.98 | 749.05 | PASS |
| 3em4 | 809.68 | 769.73 | -4.93% | 887.84 | 851.00 | FAIL |

真値とのPSNRは112および224の両方で前後完全一致。最速設定1e-4では中央5.24%低下、全区間4.46%低下。高精度1e-5は中央+5.10%、全区間+3.86%。α3e-4は画質ゲート不合格なので不採用。

## ROCm 10.2追加最適化
- ROCm 10.2のHIP Graph実行更新・捕捉改善を利用する検証。バッファの事前確保、wave32マイクロタイルのLDSバッチを256→64（mode4）に調整し、同一時刻とカメラ・モデル固定時に、投影・計数・scan・emit・radix sort・composeの全フレームをGPU graphとして捕捉し再利用。新時刻は動的経路、モデルやカメラ変更時はグラフ無効化。ベンチマーク中の固定時間・カメラでのみ検証済み。
- 動的mode4: 685.42 / 789.27 FPS（中央/全区間）。
- whole-frame HIP Graph + mode4: **705.41 / 809.58 FPS**、元の7.14版最速設定比 +2.44% / +3.27%。
- 真値PSNR不変、v5との最大RGB誤差0.0005318、RMSE 4.058e-05、quality gate PASS（<0.5/255かつ<1e-4）。5e-5より速い設定1e-4を今回の実データで個別検証。捕捉時間1.33秒/40グラフは定常fpsに含めていない。
- 3e-4や失敗した設定は採用しない。別データ、任意カメラ、モデル変更ではグラフ再構築または動的経路が必要。原論文同等の高解像度学習再現やRTX4090との同一条件比較ではない。

## ログ
- stage3_eval_before_7_14.json / stage3_eval_after_10_2.json：厳密な更新前後
- stage3_mode_tuning_10.json：LDS batchの探索
- stage3_graph_10_results.json / stage3_graph_tuned_10.json：HIP Graph、固定時刻グラフと動的経路
- numerical_regression_after_10_2.json：新環境の数値回帰テスト
- 旧環境復元用ZIP、全wheel、アップグレード詳細ログ、モデルはMS-S1 Maxローカルのみ。非商用の原データ、派生モデル、画像、動画をこの配布には含めない。
