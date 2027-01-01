# 工程与复现

运行交付的播放器请使用上一级的 [README](../README.md)。下述步骤供源码检查或重新构建时使用。

## 目录

- [pruning](pruning/README.md) 是本次增加的多视角剪枝、受控对照与复测工具。它从 data/raw 读取训练点云，全程在 CPU 上执行。
- [pipeline](pipeline) 是原项目的采集、重建、训练和转换实现。extract_frames.py 按时间窗口比较清晰度，reconstruct_pycolmap_gsplat.py 调用 pycolmap 和 gsplat。finalize_real_bundles.py 保留原筛选算法用于对照。可选的远程训练脚本使用示例主机及工作目录，运行补交包不需要执行这些脚本。
- [unity_project](unity_project) 包括渲染器、着色器、场景、交互、碰撞代理和 Unity 工程配置。
- [build-info](build-info/Unity编译与验证.md) 保存此次实际交付的 Windows 运行时脚本程序集的编译方法和验证记录。

## Unity 编辑器

使用 Unity 2022.3.62f1 打开 unity_project，选择对应平台的构建支持。源码工程和发行版共用随包模型，不要单独移动 code。每个地点有原提交、等点数优化和高质量三个目录，上一级 release 中的 StreamingAssets/Scenes 是初始 PLY 来源。首次打开时编辑器将缺失文件复制到工程内，已存在的模型不会被覆盖。六档模型额外需要约 195 MB，Unity 本身还会生成 Library 等编辑器缓存。

在 Tools → CG3DGS 中可导入模型、验证截图、构建 Windows 或 macOS。项目中的 Windows 构建目标为 Direct3D 12。macOS 的 Metal 构建入口为工程原有功能，本包未提供 Mac 可执行文件。

从本目录运行 Windows PowerShell 构建脚本，或通过 Unity 菜单构建。重新构建的输出在 code/release 下，和包根目录的交付程序分离。脚本可使用 UNITY_BIN 指定编辑器。
 
~~~powershell
.\scripts\unity_win.ps1 preflight
.\scripts\unity_win.ps1 verify
.\scripts\unity_win.ps1 build-win
~~~

命令行也可使用 scripts/unity_cli.sh。脚本内路径均以各自目录解析。scripts/package_submission.py 默认按根目录清单重新整理交付文件，使用 --dry-run 可预览。使用 --use-rebuilt 时优先采用 code/release/Windows_DX12，重建后请按实际情况更新编译记录和运行说明。

## 运行逻辑

程序从场景索引加载等点数庭院。切换高斯档位时，SceneFusionManager 重新上传所选 PLY，即使点数相同也不复用之前的高斯数据。同地点保留相机位置、视场角、光源和物理道具。切换到另一地点时，则使用新地点的推荐机位和碰撞代理。

高斯协方差由旋转及三轴尺度构造，用透视投影的一阶局部近似映射为屏幕上的椭圆。相机到高斯的方向用于一阶球谐颜色求值。Compute Shader 对可见项生成深度键并执行双调排序，渲染阶段按从远到近的顺序混合颜色。离线剪枝评分从近到远累计剩余透射率，统计的是同一混合过程里每个高斯的可见权重。

## 测试

在 code 目录内运行下列命令。原程序化场景仅作为 tests/fixtures 下的回归样本，不在六个运行入口中。涉及 shell 的原有开发测试需要 Bash 和可执行权限，Windows 播放器不需要这些环境。

~~~sh
python -B -m unittest discover -s tests
~~~

完整性检查请在包根目录执行 python code/scripts/verify_package.py。它检查交付文件的 SHA256、六套场景结构与点数、同地点的镜头和物理数据、原版与优化点云的区别及逐帧指标。


## 数学与着色实现

- 三维高斯的协方差为 Σ = R S Sᵀ Rᵀ。R 来自四元数，S 是三轴尺度构成的对角矩阵。二进制 PLY 保存对数尺度与不透明度的 logit，载入时分别取指数和 sigmoid。
- 用 W 表示从世界到相机的旋转，J 表示中心处的透视投影雅可比。屏幕协方差近似为 J W Σ Wᵀ Jᵀ。二维对角线上加入 0.3 的低通项后求取主轴及半径。F2 可观察椭球的投影。
- 用 SH0 作为底色，SH1 描述观察方向变化带来的颜色修正。半透明高斯按中心深度排序，使用预乘透明度混合。F3 显示绘制顺序，F4 对比基础颜色和一阶球谐。高不透明度区域写深度，用于近似处理高斯与虚拟网格的遮挡。
- 物理交互依赖粗略的高度场代理。长椅底下等悬空区域可能被填实。F5 显示代理线框。球体用 Blinn–Phong 着色，代理表面通过阴影着色器压暗对应位置。鼠标通过 Unity 射线检测选择道具，I 键将射线转入局部坐标后与高斯椭球求交。
- 三次贝塞尔曲线通过逐层线性插值计算漫游位置。在远离采集路线、遮挡频繁或纹理稀少的区域，三档都可能出现浮点和重建缺口。
