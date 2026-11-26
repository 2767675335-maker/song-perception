# OpenPCDet 本地适配记录

保留原项目 LICENSE。训练包包含以下本地适配，不等同于未修改的官方仓库：

- Song 的 KITTI 数据与 PointPillar 模型配置由 `tools/setup_openpcdet.py` 在目标机生成。
- 模型名修正为官方注册名 `PointPillar`；缺失道路平面数据时关闭 road plane 增强。
- detectors、backbones_3d、vfe、dense_heads、roi_heads、pfe 改为按注册键延迟导入。
  原有注册名称和模型实现保留；PointPillar 不会因其他可选模型的依赖缺失而导入失败。
  辅助实现位于 `pcdet/models/lazy_registry.py`。其他模型未在此工程验证。
- 将相关代码中的已移除 NumPy 别名 `np.int` / `np.bool` 换为 `np.int64` / `np.bool_`。
- 仓库原有 datasets 初始化已使用可选数据集导入，KITTI 不要求安装其他数据集 SDK。
- 源码包不带编译产物，在目标 WSL2 环境重新编译 CUDA 扩展。
- 安装版本记录在 `requirements-train.txt` 和 `scripts/setup_wsl.sh`，
  安装后的实际版本由 `outputs/environment-wsl-freeze.txt` 记录。

随机数据划分种子为 42。训练通过 OpenPCDet 的 `--fix_random_seed` 使用 666；
启用固定种子不保证跨 GPU/软件版本逐位复现。
