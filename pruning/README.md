# 多视角贡献度剪枝工具

该工具直接从两份 7,000 步训练产物中挑选高斯、执行与现场版相同的坐标变换并导出 Unity 可读取的一阶球谐 PLY。输入是 COLMAP 相机坐标系下已经训练完成的 3DGS 参数文件，逐顶点包含坐标、一阶球谐系数、不透明度 logit、尺度对数和旋转四元数。仅有 COLMAP 的稀疏重建点云不能代替这个训练产物。

## 目录及依赖

从补交包根目录运行以下命令。需要 Python 3.10 或更高版本及 NumPy。使用历史排序索引复现时，无需 C++ 编译器、CUDA、COLMAP 或 Unity。

```text
data/raw/
  sysu_courtyard_bench/point_cloud.ply   # 2,051,592 个高斯
  sysu_indoor_desk/point_cloud.ply       #   574,500 个高斯
code/pruning/
  prune.py                 # 命令行入口及相机、坐标变换函数
  importance.cpp           # CPU 像素混合贡献计算（C++17）
  poses.json               # 采集机位的 COLMAP 相机参数和外参
  scenes.json              # 抽样设置、演示机位、场景变换、保留数
  ranks/                   # 完整降序排名，int32 NumPy 数组
  checksums.json           # 原始输入、排名和两种输出的 SHA256
```

```bash
python -m pip install numpy
python code/pruning/prune.py --raw-dir data/raw --out-dir reproduced
```

输出 `reproduced/equal/<场景>/point_cloud.ply` 和 `reproduced/high/<场景>/point_cloud.ply`。各 PLY 按原始模型中的点序写出，以便核对和载入。

| 场景 | 原始高斯数 | `equal`（固定原提交点数） | `high`（现场展示点数） |
| --- | ---: | ---: | ---: |
| `sysu_courtyard_bench` | 2,051,592 | 160,000 | 1,040,000 |
| `sysu_indoor_desk` | 574,500 | 120,000 | 520,000 |

用 `--scene sysu_indoor_desk` 可仅处理书桌，用 `--scene sysu_courtyard_bench` 可仅处理庭院。`--raw-dir` 和 `--out-dir` 也可指定其他相对或绝对目录。原始输入文件由 SHA256 校验，避免重排过或改动过的点云误用历史排名。

## 从相机参数重新评分

重新评分会在 CPU 上编译和运行 `importance.cpp`。在 macOS 上需安装 Xcode Command Line Tools（`clang++`），Linux 上需安装 C++17 编译器 `g++`，Windows 上需安装 Visual Studio Build Tools 的 Desktop development with C++ 并在 x64 Native Tools Command Prompt 中运行。脚本默认自动编译临时共享库。

```bash
python code/pruning/prune.py --raw-dir data/raw --out-dir recomputed --recompute --save-rank-dir recomputed/ranks
```

也可以在 `code/pruning` 目录手动编译并将共享库路径传给 `--library`。例如：

```bash
# macOS
clang++ -std=c++17 -O3 -fPIC -dynamiclib importance.cpp -o importance.dylib
# Linux
g++ -std=c++17 -O3 -fPIC -shared importance.cpp -o importance.so
# Windows (x64 Native Tools Command Prompt)
cl /nologo /O2 /EHsc /std:c++17 /LD importance.cpp /Fe:importance.dll
```

回到包根目录，在上面的 `--recompute` 命令追加 `--library code/pruning/importance.dll`（按平台替换扩展名）。重新评分结束后，脚本会输出与历史排名的位置差异、两种点集重合数以及输出文件的 SHA256。不同编译器的浮点运算和相同深度点的排序实现可能造成微小差异。随附排名能够固定选点集合，坐标变换的浮点末位也可能受 NumPy 和 BLAS 实现影响。

## 算法与参数

1. 庭院从 189 个采集机位中等间隔抽取 25 个候选机位，排除原参考机位（实际保留 24 个）。书桌从 83 个机位抽取 15 个候选机位，排除原参考机位（实际保留 14 个）。每个场景另加 2 个演示机位。采集视图按宽度 1280 等比计算高度和内参，演示视图尺寸为 1280×720。具体参数在两份 JSON 中。
2. 对每个视角，将高斯球的三维协方差投影到屏幕，沿深度从近到远遍历覆盖像素。在每个像素上，对于第 i 个高斯记录混合权重 `T_i * alpha_i`，其中 `T_i` 是前方高斯累积后尚未遮挡的透射率。单视角贡献为该高斯所有覆盖像素的权重之和。
3. 对每个视角贡献取平方根并求加权和，普通采集机位权重 1，演示机位权重 2.5。加上 `0.0001 * sigmoid(opacity_logit)`；不透明度小于 0.01 的高斯将总得分乘 0.002。在全体训练高斯上按此得分降序稳定排序，分别截取所需点数；无需实拍参考图。
4. 使用固定的场景相似变换将位置、尺度、旋转四元数和一阶球谐系数转换至 Unity 坐标系。直接导出排名选出的高斯，保持原训练不透明度。此步骤保留新优化版本的完整空间范围和尺度。

## 本次复现核验

使用 macOS arm64、Python 3.13.11、NumPy 2.4.4 和 Apple Clang 21.0.0，从原始训练点云完整重新计算两场景的排名并生成四份输出。现场点数版的两份 PLY 与实际现场展示压缩包中的 PLY 各自 SHA256 完全相同；四份输出的历史排名复现也均与重新评分结果的 SHA256 一致。Windows 和 Linux 的编译命令随源码提供，尚未在这两个平台上实际运行。

## 复测说明

从补交包根目录运行，需 Python 3.10+、NumPy、Pillow 9.1+ 及上述平台的 C++17 编译器。Windows 建议使用 x64 Native Tools Command Prompt。下列命令均在临时目录编译离线光栅器。

~~~sh
python code/pruning/verify_views.py --root . --pruning-dir code/pruning
python code/pruning/check_scoring.py
~~~

第一条从 data/references 读取庭院 29、118 和书桌 13、52 四张去畸变参考图，分别渲染原提交、等点数优化、高质量和全量点云。第二条对固定候选范围或全体候选，分别使用原评分与多视角评分，比较评分方法和候选范围的影响。

两份结果写在 verification 目录，可与 demo/metrics/psnr_4.csv、demo/metrics/score_ablation.csv 逐行比较。不同平台浮点实现可能产生微小误差。重新生成四份 PLY 及排名时，使用 reproduced、recomputed 等独立目录，复测命令默认读取随包发行资源。

重新训练需要原始采集数据和训练环境。本包包含从训练结果重新剪枝所需的输入和四个机位的原始参考图，其余采集视角提供逐帧统计结果。
