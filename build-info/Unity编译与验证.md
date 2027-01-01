# Windows 运行时脚本的编译与验证

沿用原交付包的 Unity Windows Player、Mono、DX12 渲染资源和其他依赖。此次重编译的是 `CG_3DGS_Unity_Data/Managed/Assembly-CSharp.dll`。源码位于 Unity 工程的 `Assets/Scripts` 下，涉及 Core、Fusion、Gameplay、Interaction、Perf 共 17 个 C# 文件。Editor 目录仅供 Unity 编辑器使用。

## 复现编译

在一个空目录内准备以下内容。目录名与同附的 `compile.rsp` 保持一致。

1. 将上面五个源码目录复制到 `src/`，例如 `src/Fusion/SceneFusionManager.cs`。
2. 从交付包的 `CG_3DGS_Unity_Data/Managed/` 复制 `UnityEngine*.dll` 到 `Managed/`。编译只引用响应文件列出的模块。
3. 解压 NuGet 的 `NETStandard.Library.Ref` 2.1.0，保留 `ref/netstandard2.1/netstandard.dll`。另解压 `Microsoft.Net.Compilers.Toolset` 4.12.0，保留 `tasks/netcore/bincore/` 和其中依赖。编译机使用 .NET Runtime 8.0.16。
4. 将 `compile.rsp` 放在该目录的根部，执行以下命令。编译使用 C# 9、AnyCPU、优化及确定性构建，目标平台宏见响应文件。

```sh
dotnet tasks/netcore/bincore/csc.dll -noconfig -nologo @compile.rsp -out:Assembly-CSharp.dll
```

本次 DLL 的 SHA-256 为 `2ad305a8e69159fa36b4361b6e3bd9ed0ad822b0920fbfa4f842e9480bef5a79`。使用同一工具链对现场版源码编译，输出与现场版 DLL 逐字节一致。对补充版独立编译两次，输出也逐字节一致。普通用户直接运行包内 Windows 程序即可。

## 已验证的范围

- 读取程序集元数据，确认 IL-only、程序集名称、版本和引用集合与原版及现场版相符。对照了项目命名空间中的方法名称，排除编译器生成的局部函数和静态初始化器。
- 在 .NET 中调用新 DLL 的场景映射方法，检查打乱目录后的优先级、六个数字槽位、T 的两套循环、所有地点配对、未知目录及两套垂直视场角。
- 在 .NET 中调用新 DLL 的两套清单解析器及 `GaussianSplatPlyLoader.LoadPlyDetailed`，从发布目录载入六套数据。核对清单点数、SH1、64 字节 CPU 记录和每点 9 个 SH1 系数。遍历检查数值有限、缩放为正、透明度处于 0 至 1。对同一地点核对三档机位、光源、边界、信标和碰撞网格。
- 静态核对同地点换档会按完整场景名重新读取点云，即使总点数相同也重新上传缓冲、清除拾取并恢复 F5 线框。F9 仍按当前场景目录读取 PLY 大小，写入原格式的 `benchmark_fps_report.csv`，下一次运行会覆盖前一次的报告。

以上检查在 macOS 完成，尚未实测 Windows/DX12 画面、输入、帧率及 F9 报告。建议在 Windows 上依次按 1、5、3、T，再按 2、6、4、T，在同一机位检查三档差异。按 H 核对档位与点数，按 V、B、R 检查道具、漫游和复位。高质量档会同步读取较大的 PLY，载入时可能短暂停顿。
