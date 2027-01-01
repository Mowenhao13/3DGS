// CG3DGS Track 3 - Editor namespace compatibility forwarders.
// The canonical implementation lives in CG3DGS.EditorTools.BatchBuildAndVerify. This file mirrors
// the same entrypoints under the CG3DGS.Editor namespace so both of these batchmode invocations work:
//   -executeMethod CG3DGS.EditorTools.BatchBuildAndVerify.BuildMacOS
//   -executeMethod CG3DGS.Editor.BatchBuildAndVerify.BuildMacOS
// No emojis.

using UnityEngine;
using UnityEditor;

namespace CG3DGS.Editor
{
    public static class BatchBuildAndVerify
    {
        [MenuItem("Tools/CG3DGS/Compat/Verify And Render Screenshots")]
        public static void VerifyAndRenderScreenshots()
        {
            EditorTools.BatchBuildAndVerify.VerifyAndRenderScreenshots();
        }

        public static void CaptureVerificationFrames()
        {
            EditorTools.BatchBuildAndVerify.CaptureVerificationFrames();
        }

        [MenuItem("Tools/CG3DGS/Compat/Build macOS (Metal)")]
        public static void BuildMacOS()
        {
            EditorTools.BatchBuildAndVerify.BuildMacOS();
        }

        public static void BuildWindowsDX12()
        {
            EditorTools.BatchBuildAndVerify.BuildWindowsDX12();
        }

        public static void BuildWindows64()
        {
            EditorTools.BatchBuildAndVerify.BuildWindows64();
        }

        public static void RunBenchmarkHeadless()
        {
            EditorTools.BatchBuildAndVerify.RunBenchmarkHeadless();
        }

        public static void AssertWindowsDirect3D12Only()
        {
            EditorTools.BatchBuildAndVerify.AssertWindowsDirect3D12Only();
        }

        public static void ConfigurePlayerSettings()
        {
            EditorTools.BatchBuildAndVerify.ConfigurePlayerSettings();
        }
    }
}
