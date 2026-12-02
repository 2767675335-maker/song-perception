# PointPillars 三类别 batch 2 从头重训（本机 GTX 1060）

- 配置：`song_retrain_pointpillars_batch2.yaml`（相对原三类配置只改 BATCH_SIZE_PER_GPU 1→2、LR 0.001→0.002，pillar 0.16 m）
- 训练：2026-11-30 16:10 → 2026-12-02 01:20，80 轮，seed 666
- 日志：`train_20261130-161018.log`，第 80 轮验证集评估在文件末尾
- 验证集（1,218 帧）Moderate 3D AP_R40：汽车 78.90 / 行人 43.96 / 骑行者 74.07
- 权重未上传（`checkpoint_epoch_80.pth` 约 58MB，留在本机）
