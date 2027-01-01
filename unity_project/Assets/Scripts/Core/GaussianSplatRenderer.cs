using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace CG3DGS.Core
{
    /// <summary>
    /// Splat visualization modes bound to F1..F6 in the demo scene.
    /// </summary>
    public enum SplatDebugMode
    {
        NormalSH = 0,
        EllipsoidGeometry = 1,
        DepthOrderHeatmap = 2,
        DiffuseVsFullSH = 3,
        ColliderOverlay = 4,
        NprStylizedToon = 5
    }

    /// <summary>
    /// GPU Gaussian splat renderer. Loads CPU splat records into a StructuredBuffer,
    /// dispatches the CSPreprocessAndProject + bitonic sort kernels each frame, and draws
    /// the sorted visible splats with CommandBuffer.DrawProcedural using the
    /// CG3DGS/GaussianSplatRender shader. Pure safe C#: no unsafe code, no native plugins.
    /// </summary>
    public class GaussianSplatRenderer : MonoBehaviour
    {
        private const string ComputeShaderResourcePath = "Shaders/GaussianSplatCompute";
        private const string RenderShaderResourcePath = "Shaders/GaussianSplatRender";

        private const int SplatProjStride = 96;

        [Header("Loading")]
        [Tooltip("Scene folder (StreamingAssets/Scenes relative or absolute) loaded on Start when set.")]
        public string sceneFolderOnStart = string.Empty;

        [Header("Debug / Principle Visualization (F1..F6)")]
        [SerializeField] private SplatDebugMode debugMode = SplatDebugMode.NormalSH;

        [Header("Culling and LOD")]
        [SerializeField] private bool enableFrustumCulling = true;
        [SerializeField] private bool enableDistanceLod = false;
        [SerializeField] private float lodNearDistance = 6f;
        [SerializeField] private float maxRenderDistance = 120f;

        [Header("Rendering")]
        [SerializeField] private float globalScaleMultiplier = 1f;
        [SerializeField] private Color dynamicLightTint = Color.white;
        [SerializeField] private Vector3 pointLightPos = Vector3.zero;
        [SerializeField] private Color pointLightColor = Color.clear;
        [SerializeField] private float pointLightRange = 8f;
        [SerializeField] private bool enableDepthSorting = true;
        [SerializeField] private bool enableDepthWrite = true;
        [SerializeField, Range(0f, 1f)] private float depthWriteThreshold = 0.98f;
        [SerializeField] private bool renderSplats = true;
        [SerializeField] private bool renderInEditor = true;
        [SerializeField] private float dynamicLightBlend = 0.5f;

        private ComputeShader computeShader;
        private Material splatMaterial;
        private Camera targetCamera;

        private ComputeBuffer splatBuffer;
        private ComputeBuffer shRest1Buffer;
        private ComputeBuffer shRest1FallbackBuffer;
        private ComputeBuffer visibleBuffer;
        private ComputeBuffer sortKeyBuffer;
        private ComputeBuffer sortIndexBuffer;
        private ComputeBuffer sortPayloadBuffer;
        private ComputeBuffer counterBuffer;

        private GaussianSplatCPU[] cpuSplats;
        private int cpuShDegree;
        private int splatCount;

        private int paddedCount;
        private uint[] counterData = new uint[4];
        private Vector4[] frustumPlanes = new Vector4[6];
        private Vector4[] focalData = new Vector4[1];

        private MaterialPropertyBlock propertyBlock;
        private Mesh colliderLines;
        private CommandBuffer draws;
        private Camera drawCamera;
        private int lastGpuVisibleCount;

        /// <summary>Invoked after LoadSceneSplatData finishes uploading buffers.</summary>
        public event Action<int, int> SceneLoaded;

        public int TotalSplatCount
        {
            get { return splatCount; }
        }

        public int VisibleSplatCount
        {
            get { return lastGpuVisibleCount; }
        }

        public SplatDebugMode DebugMode
        {
            get { return debugMode; }
            set
            {
                debugMode = value;
                ApplyMaterialProperties();
            }
        }

        public bool EnableFrustumCulling
        {
            get { return enableFrustumCulling; }
            set { enableFrustumCulling = value; }
        }

        public bool EnableDistanceLod
        {
            get { return enableDistanceLod; }
            set { enableDistanceLod = value; }
        }

        public float LodNearDistance
        {
            get { return lodNearDistance; }
            set { lodNearDistance = Mathf.Max(0.01f, value); }
        }

        public float MaxRenderDistance
        {
            get { return maxRenderDistance; }
            set { maxRenderDistance = Mathf.Max(0.1f, value); }
        }

        public float GlobalScaleMultiplier
        {
            get { return globalScaleMultiplier; }
            set
            {
                globalScaleMultiplier = Mathf.Max(0.0001f, value);
                ApplyMaterialProperties();
            }
        }

        public Color DynamicLightTint
        {
            get { return dynamicLightTint; }
            set { dynamicLightTint = value; }
        }

        public Vector3 PointLightPos
        {
            get { return pointLightPos; }
            set { pointLightPos = value; }
        }

        public Color PointLightColor
        {
            get { return pointLightColor; }
            set { pointLightColor = value; }
        }

        public float PointLightRange
        {
            get { return pointLightRange; }
            set { pointLightRange = Mathf.Max(0f, value); }
        }

        /// <summary>
        /// When true (default) visible splats are sorted back-to-front with the GPU bitonic
        /// sort kernels so alpha blending is exact. When false the splats render in raw
        /// append order, which demonstrates the Lecture 08 depth/transparency alpha-blending
        /// artifacts in the classroom demo.
        /// </summary>
        public bool EnableDepthSorting
        {
            get { return enableDepthSorting; }
            set { enableDepthSorting = value; }
        }

        public bool EnableDepthWrite
        {
            get { return enableDepthWrite; }
            set { enableDepthWrite = value; }
        }

        public float DepthWriteThreshold
        {
            get { return depthWriteThreshold; }
            set { depthWriteThreshold = Mathf.Clamp01(value); }
        }

        public int ShDegree
        {
            get { return cpuShDegree; }
        }

        public GaussianSplatCPU[] CpuSplats
        {
            get { return cpuSplats; }
        }

        public Material SplatMaterial
        {
            get { return splatMaterial; }
        }

        public void LoadSceneSplatData(GaussianSplatPlyLoader.LoadResult data)
        {
            LoadSceneSplatData(data.splats, data.shDegree);
            if (data.shDegree <= 1)
            {
                SetShDegree1Rest(data.shRest);
                return;
            }
            // Higher degrees store additional coefficients within each color channel.
            int channelStride = data.shRest.Length / (splatCount * 3);
            var firstOrder = new float[splatCount * 9];
            for (int i = 0; i < splatCount * 3; i++)
                Array.Copy(data.shRest, i * channelStride, firstOrder, i * 3, 3);
            SetShDegree1Rest(firstOrder);
        }

        /// <summary>
        /// Uploads CPU splat data to the GPU. shDegree records the spherical harmonics
        /// degree of the source PLY (0..3); the GPU currently evaluates DC plus SH1.
        /// </summary>
        public void LoadSceneSplatData(GaussianSplatCPU[] splats, int shDegree)
        {
            if (splats == null)
            {
                throw new ArgumentNullException("splats");
            }

            ReleaseBuffers();
            cpuSplats = splats;
            cpuShDegree = shDegree;
            splatCount = splats.Length;
            lastGpuVisibleCount = 0;

            if (splatCount == 0)
            {
                return;
            }

            EnsureComputeAndMaterial();
            paddedCount = NextPowerOfTwo(splatCount);

            splatBuffer = new ComputeBuffer(splatCount, GaussianSplatCPU.StrideBytes);
            splatBuffer.SetData(splats);

            visibleBuffer = new ComputeBuffer(paddedCount, SplatProjStride);
            sortKeyBuffer = new ComputeBuffer(paddedCount, 4);
            sortIndexBuffer = new ComputeBuffer(paddedCount, 4);
            sortPayloadBuffer = new ComputeBuffer(paddedCount, 4);
            counterBuffer = new ComputeBuffer(4, 4);

            // Always bind a valid _ShRest1 buffer: unbound StructuredBuffers are undefined on Metal.
            shRest1FallbackBuffer = new ComputeBuffer(9, 4);
            shRest1FallbackBuffer.SetData(new float[9]);

            propertyBlock = new MaterialPropertyBlock();
            ApplyMaterialProperties();

            if (SceneLoaded != null)
            {
                SceneLoaded(splatCount, cpuShDegree);
            }
        }

        /// <summary>
        /// Optional SH degree 1 rest coefficients (9 floats per splat: 3 channels x 3 coeffs),
        /// uploaded as a separate StructuredBuffer so the 64-byte splat stride stays fixed.
        /// </summary>
        public void SetShDegree1Rest(float[] shRest1PerSplat)
        {
            if (shRest1PerSplat == null || splatCount == 0)
            {
                return;
            }

            if (shRest1PerSplat.Length < splatCount * 9)
            {
                throw new ArgumentException("SH1 rest buffer needs 9 floats per splat");
            }

            if (shRest1Buffer != null)
            {
                shRest1Buffer.Release();
            }

            shRest1Buffer = new ComputeBuffer(splatCount * 9, sizeof(float));
            shRest1Buffer.SetData(shRest1PerSplat);
        }

        [SerializeField] private float colliderOverlayCreaseAngle = 25f;
        [SerializeField] private float colliderOverlayHeightLimit = 0f; // <= 0 means no height cutoff.

        /// <summary>
        /// Builds the F5 wireframe overlay mesh from a proxy collider.
        /// For axis-aligned heightfield/voxel boxes, welds shared edges on millimetre grid keys
        /// and skips triangulation diagonals. For general diagonal triangle meshes (e.g. TSDF or
        /// Poisson colliders), extracts boundary edges plus sharp crease edges exceeding
        /// colliderOverlayCreaseAngle so curved/sloped surfaces remain legible.
        /// </summary>
        public void SetColliderOverlay(Mesh proxy)
        {
            ReleaseColliderLines();
            if (proxy == null) return;
            Vector3[] vertices = proxy.vertices;
            int[] triangles = proxy.triangles;
            var lines = new List<int>();
            bool useHeightLimit = colliderOverlayHeightLimit > 0f;
            float ceiling = proxy.bounds.min.y + colliderOverlayHeightLimit;

            // Detect whether this mesh contains diagonal (non-axis-aligned) edges.
            int nonAxisEdges = 0;
            int sampledEdges = 0;
            for (int i = 0; i < triangles.Length && sampledEdges < 300; i += 3)
            {
                int a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
                Vector3Int va = Vector3Int.RoundToInt(vertices[a] * 1000f);
                Vector3Int vb = Vector3Int.RoundToInt(vertices[b] * 1000f);
                Vector3Int vc = Vector3Int.RoundToInt(vertices[c] * 1000f);
                int axesAB = (va.x != vb.x ? 1 : 0) + (va.y != vb.y ? 1 : 0) + (va.z != vb.z ? 1 : 0);
                int axesBC = (vb.x != vc.x ? 1 : 0) + (vb.y != vc.y ? 1 : 0) + (vb.z != vc.z ? 1 : 0);
                int axesCA = (vc.x != va.x ? 1 : 0) + (vc.y != va.y ? 1 : 0) + (vc.z != va.z ? 1 : 0);
                if (axesAB > 1) nonAxisEdges++;
                if (axesBC > 1) nonAxisEdges++;
                if (axesCA > 1) nonAxisEdges++;
                sampledEdges += 3;
            }
            bool isGeneralMesh = sampledEdges > 0 && nonAxisEdges > sampledEdges * 0.4f;

            if (!isGeneralMesh)
            {
                // Heightfield / 3D voxel occupancy box mesh: keep unique orthogonal edges only.
                var edges = new HashSet<(Vector3Int, Vector3Int)>();
                for (int i = 0; i < triangles.Length; i++)
                {
                    int a = triangles[i], b = triangles[i % 3 == 2 ? i - 2 : i + 1];
                    Vector3 p = vertices[a], q = vertices[b];
                    if (useHeightLimit && Mathf.Max(p.y, q.y) > ceiling) continue;
                    Vector3Int u = Vector3Int.RoundToInt(p * 1000f);
                    Vector3Int v = Vector3Int.RoundToInt(q * 1000f);
                    int axes = (u.x != v.x ? 1 : 0) + (u.y != v.y ? 1 : 0) + (u.z != v.z ? 1 : 0);
                    if (axes != 1) continue;
                    if (u.x > v.x || (u.x == v.x && (u.y > v.y || (u.y == v.y && u.z > v.z)))) (u, v) = (v, u);
                    if (!edges.Add((u, v))) continue;
                    lines.Add(a);
                    lines.Add(b);
                }
            }
            else
            {
                // General TSDF/Poisson mesh: keep boundary edges and crease edges above threshold.
                float cosThreshold = Mathf.Cos(colliderOverlayCreaseAngle * Mathf.Deg2Rad);
                var edgeMap = new Dictionary<(Vector3Int, Vector3Int), (int a, int b, Vector3 normal, int count)>();
                for (int i = 0; i + 2 < triangles.Length; i += 3)
                {
                    int i0 = triangles[i], i1 = triangles[i + 1], i2 = triangles[i + 2];
                    Vector3 p0 = vertices[i0], p1 = vertices[i1], p2 = vertices[i2];
                    if (useHeightLimit && Mathf.Max(p0.y, Mathf.Max(p1.y, p2.y)) > ceiling) continue;
                    Vector3 n = Vector3.Cross(p1 - p0, p2 - p0);
                    if (n.sqrMagnitude < 1e-12f) continue;
                    n.Normalize();

                    int[] triIdx = { i0, i1, i2 };
                    for (int e = 0; e < 3; e++)
                    {
                        int a = triIdx[e];
                        int b = triIdx[(e + 1) % 3];
                        Vector3Int u = Vector3Int.RoundToInt(vertices[a] * 1000f);
                        Vector3Int v = Vector3Int.RoundToInt(vertices[b] * 1000f);
                        if (u.x > v.x || (u.x == v.x && (u.y > v.y || (u.y == v.y && u.z > v.z)))) (u, v) = (v, u);
                        var key = (u, v);
                        if (!edgeMap.TryGetValue(key, out var rec))
                        {
                            edgeMap[key] = (a, b, n, 1);
                        }
                        else if (rec.count == 1)
                        {
                            if (Vector3.Dot(rec.normal, n) < cosThreshold)
                            {
                                lines.Add(rec.a);
                                lines.Add(rec.b);
                            }
                            edgeMap[key] = (rec.a, rec.b, rec.normal, 2);
                        }
                    }
                }
                foreach (var rec in edgeMap.Values)
                {
                    if (rec.count == 1)
                    {
                        lines.Add(rec.a);
                        lines.Add(rec.b);
                    }
                }
            }

            colliderLines = new Mesh { indexFormat = proxy.indexFormat, vertices = vertices };
            colliderLines.SetIndices(lines.ToArray(), MeshTopology.Lines, 0);
        }

        private void ReleaseColliderLines()
        {
            if (colliderLines == null) return;
            if (Application.isPlaying) Destroy(colliderLines);
            else DestroyImmediate(colliderLines);
            colliderLines = null;
        }

        /// <summary>Releases all GPU buffers. Safe to call repeatedly.</summary>
        public void ReleaseBuffers()
        {
            DetachDraws();
            ReleaseColliderLines();
            Release(ref splatBuffer);
            Release(ref shRest1Buffer);
            Release(ref shRest1FallbackBuffer);
            Release(ref visibleBuffer);
            Release(ref sortKeyBuffer);
            Release(ref sortIndexBuffer);
            Release(ref sortPayloadBuffer);
            Release(ref counterBuffer);
            paddedCount = 0;
        }

        /// <summary>
        /// CPU ray pick against the splat ellipsoids. Transforms the ray into each splat's
        /// normalized unit-ellipsoid space (inverse rotation, inverse scale) and solves the
        /// analytical quadratic, so the hit is the true ellipsoid surface rather than a
        /// bounding sphere approximation (Lecture 09 / Assignment 3).
        /// </summary>
        public bool RaycastEllipsoid(Ray worldRay, out int hitIndex, out float hitDistance, out GaussianSplatCPU hitSplat)
        {
            hitIndex = -1;
            hitDistance = 0f;
            hitSplat = default(GaussianSplatCPU);

            if (cpuSplats == null || cpuSplats.Length == 0 || worldRay.direction.sqrMagnitude < 1e-12f)
            {
                return false;
            }

            float scale = Mathf.Max(globalScaleMultiplier, 1e-6f);
            Matrix4x4 worldToLocal = transform.worldToLocalMatrix;
            Vector3 rayOrigin = worldToLocal.MultiplyPoint3x4(worldRay.origin);
            Vector3 rayDirection = worldToLocal.MultiplyVector(worldRay.direction.normalized);
            float bestDistance = float.MaxValue;
            int bestIndex = -1;

            for (int i = 0; i < cpuSplats.Length; i++)
            {
                GaussianSplatCPU s = cpuSplats[i];
                if (s.opacityLinear < 0.05f)
                {
                    continue;
                }

                Vector3 center = s.pos;
                float sx = Mathf.Max(s.scaleLinear.x * scale, 1e-6f);
                float sy = Mathf.Max(s.scaleLinear.y * scale, 1e-6f);
                float sz = Mathf.Max(s.scaleLinear.z * scale, 1e-6f);

                // World ray into the splat's local (rotated) frame.
                Quaternion rotation = new Quaternion(s.rotQuat.x, s.rotQuat.y, s.rotQuat.z, s.rotQuat.w);
                Quaternion inverseRotation = Quaternion.Inverse(rotation);
                Vector3 localOrigin = inverseRotation * (rayOrigin - center);
                Vector3 localDir = inverseRotation * rayDirection;

                // Normalize the ellipsoid into a unit sphere.
                localOrigin = new Vector3(localOrigin.x / sx, localOrigin.y / sy, localOrigin.z / sz);
                localDir = new Vector3(localDir.x / sx, localDir.y / sy, localDir.z / sz);

                // Find the closest point on the transformed ray first. This avoids
                // subtracting two nearly equal squared distances for tiny splats.
                float a = Vector3.Dot(localDir, localDir);
                if (a <= 0f) continue;
                float tClosest = -Vector3.Dot(localOrigin, localDir) / a;
                Vector3 closest = localOrigin + tClosest * localDir;
                float chordSquared = 1f - closest.sqrMagnitude;
                if (chordSquared < 0f) continue;
                float halfChord = Mathf.Sqrt(chordSquared / a);
                float tEnter = tClosest - halfChord;
                float tExit = tClosest + halfChord;
                if (tEnter < 0f)
                {
                    tEnter = tExit;   // camera starts inside this ellipsoid
                }

                // Affine transforms preserve t when applied to both origin and
                // direction. Only the original world direction is normalized.
                if (tEnter < 0f || tEnter >= bestDistance) continue;
                bestDistance = tEnter;
                bestIndex = i;
            }

            if (bestIndex < 0)
            {
                hitIndex = -1;
                hitDistance = 0f;
                hitSplat = default(GaussianSplatCPU);
                return false;
            }

            hitIndex = bestIndex;
            hitDistance = bestDistance;
            hitSplat = cpuSplats[bestIndex];
            return true;
        }

        protected virtual void Awake()
        {
            targetCamera = GetComponent<Camera>();
            if (targetCamera == null)
            {
                targetCamera = Camera.main;
            }
            EnsureComputeAndMaterial();
        }

        protected virtual void Start()
        {
            if (!string.IsNullOrEmpty(sceneFolderOnStart))
            {
                LoadSceneFolder(sceneFolderOnStart);
            }
        }

        protected virtual void OnEnable()
        {
            Camera.onPreCull -= OnCameraPreCull;
            Camera.onPreCull += OnCameraPreCull;
        }

        protected virtual void OnDisable()
        {
            Camera.onPreCull -= OnCameraPreCull;
            DetachDraws();
        }

        private void DetachDraws()
        {
            if (draws == null) return;
            if (drawCamera != null) drawCamera.RemoveCommandBuffer(CameraEvent.BeforeForwardAlpha, draws);
            draws.Release();
            draws = null;
            drawCamera = null;
        }

        protected virtual void OnDestroy()
        {
            ReleaseBuffers();
            if (splatMaterial != null)
            {
                if (Application.isPlaying) Destroy(splatMaterial);
                else DestroyImmediate(splatMaterial);
            }
            splatMaterial = null;
        }

        /// <summary>
        /// Loads a scene folder (absolute or StreamingAssets/Scenes relative) containing
        /// scene_manifest.json, point_cloud.ply and proxy_collider.obj.
        /// </summary>
        public SceneManifestData LoadSceneFolder(string sceneFolder)
        {
            string resolved = ResolveSceneFolder(sceneFolder);
            SceneManifestData manifest = SceneManifestData.LoadSceneFolder(resolved);
            LoadSceneSplatData(GaussianSplatPlyLoader.LoadPlyDetailed(manifest.PlyPath));
            return manifest;
        }

        /// <summary>Convenience wrapper that loads a scene by id under the StreamingAssets root.</summary>
        public SceneManifestData LoadSceneById(string sceneId)
        {
            return LoadSceneFolder(Path.Combine(GetStreamingAssetsScenesRoot(), sceneId));
        }

        public static string GetStreamingAssetsScenesRoot()
        {
            string dataPath = Application.isEditor
                ? Path.Combine(Directory.GetParent(Application.dataPath).FullName, "Assets")
                : Application.dataPath;
            return Path.Combine(dataPath, "StreamingAssets", "Scenes");
        }

        private static string ResolveSceneFolder(string sceneFolder)
        {
            if (Path.IsPathRooted(sceneFolder) && Directory.Exists(sceneFolder))
            {
                return sceneFolder;
            }

            string candidate = Path.Combine(GetStreamingAssetsScenesRoot(), sceneFolder);
            if (Directory.Exists(candidate))
            {
                return candidate;
            }

            string editorCandidate = Path.Combine(
                Directory.GetParent(Application.dataPath).FullName, "Assets", "StreamingAssets", "Scenes", sceneFolder);
            if (Directory.Exists(editorCandidate))
            {
                return editorCandidate;
            }

            return sceneFolder;
        }

        private void EnsureComputeAndMaterial()
        {
            if (computeShader == null)
            {
                computeShader = Resources.Load<ComputeShader>(ComputeShaderResourcePath);
                if (computeShader == null)
                {
                    Debug.LogError("GaussianSplatRenderer: missing ComputeShader at Resources/" + ComputeShaderResourcePath);
                }
            }

            if (splatMaterial == null)
            {
                Shader shader = Resources.Load<Shader>(RenderShaderResourcePath);
                if (shader == null)
                {
                    Debug.LogError("GaussianSplatRenderer: missing Shader at Resources/" + RenderShaderResourcePath);
                    return;
                }
                splatMaterial = new Material(shader);
                splatMaterial.hideFlags = HideFlags.HideAndDontSave;
            }
        }

        private void ApplyMaterialProperties()
        {
            if (splatMaterial == null)
            {
                return;
            }

            splatMaterial.SetInt("_DebugMode", (int)debugMode);
            splatMaterial.SetFloat("_GlobalScale", globalScaleMultiplier);
            splatMaterial.SetColor("_Color", dynamicLightTint);
            splatMaterial.SetFloat("_DepthWriteThreshold", depthWriteThreshold);
            splatMaterial.SetFloat("_EnableDepthWrite", enableDepthWrite ? 1f : 0f);
        }

        private void OnCameraPreCull(Camera cam)
        {
            if (!renderSplats || cpuSplats == null || cpuSplats.Length == 0)
            {
                return;
            }

            if (cam == null)
            {
                return;
            }

            // Shadow maps, reflection probes and similar auxiliary cameras must never receive
            // splat draws: they are not the gameplay view and would waste GPU time.
            if (cam.cameraType != CameraType.Game && cam.cameraType != CameraType.SceneView)
            {
                return;
            }

            // Late-resolve the target camera: the runtime bootstrap creates this renderer
            // before the main camera exists, so Awake cannot always bind it.
            if (targetCamera == null)
            {
                targetCamera = GetComponent<Camera>();
                if (targetCamera == null)
                {
                    targetCamera = Camera.main;
                }
            }

            if (targetCamera != null && cam != targetCamera)
            {
                return;
            }

            if (!Application.isPlaying && !renderInEditor)
            {
                return;
            }

            RenderSplats(cam);
        }

        /// <summary>Executes the compute dispatches and issues the procedural draws.</summary>
        public void RenderSplats(Camera cam)
        {
            if (computeShader == null || splatMaterial == null || splatBuffer == null)
            {
                return;
            }

            Camera camera = cam != null ? cam : targetCamera;
            if (camera == null)
            {
                return;
            }

            if (propertyBlock == null)
            {
                propertyBlock = new MaterialPropertyBlock();
            }

            ApplyMaterialProperties();

            // Reset the visible counter for this frame.
            counterData[0] = 0;
            counterData[1] = 0;
            counterData[2] = 0;
            counterData[3] = 0;
            counterBuffer.SetData(counterData);

            Matrix4x4 view = camera.worldToCameraMatrix;
            Matrix4x4 objectToWorld = transform.localToWorldMatrix;
            Matrix4x4 vpStd = camera.projectionMatrix * view * objectToWorld;

            Plane[] planes = GeometryUtility.CalculateFrustumPlanes(vpStd);
            for (int i = 0; i < 6; i++)
            {
                frustumPlanes[i] = new Vector4(planes[i].normal.x, planes[i].normal.y, planes[i].normal.z, planes[i].distance);
            }

            float fovRad = camera.fieldOfView * Mathf.Deg2Rad;
            float focalY = camera.pixelHeight * 0.5f / Mathf.Tan(fovRad * 0.5f);
            // Square pixels: p00 * width / 2 == p11 * height / 2 == focalY.
            float focalX = focalY;
            focalData[0] = new Vector4(focalX, focalY, 0f, 0f);

            int preprocessKernel = computeShader.FindKernel("CSPreprocessAndProject");
            int initKernel = computeShader.FindKernel("CSInitSortKeys");
            int sortKernel = computeShader.FindKernel("CSBitonicSortStep");

            computeShader.SetBuffer(preprocessKernel, "_Splats", splatBuffer);
            // Always bind _ShRest1 (fallback when unused); unbound buffers are undefined on Metal.
            computeShader.SetBuffer(preprocessKernel, "_ShRest1",
                shRest1Buffer != null ? shRest1Buffer : shRest1FallbackBuffer);
            computeShader.SetInt("_HasShRest", shRest1Buffer != null ? 1 : 0);

            computeShader.SetBuffer(preprocessKernel, "_VisibleSplats", visibleBuffer);
            computeShader.SetBuffer(preprocessKernel, "_SortKeys", sortKeyBuffer);
            computeShader.SetBuffer(preprocessKernel, "_SortIndices", sortIndexBuffer);
            computeShader.SetBuffer(preprocessKernel, "_SortPayload", sortPayloadBuffer);
            computeShader.SetBuffer(preprocessKernel, "_VisibleCounter", counterBuffer);

            computeShader.SetInt("_SplatCount", splatCount);
            computeShader.SetInt("_PaddedCount", paddedCount);
            computeShader.SetMatrix("_MatrixVP", vpStd);
            computeShader.SetMatrix("_MatrixView", view);
            computeShader.SetMatrix("_MatrixObjectToWorld", objectToWorld);
            computeShader.SetVector("_ScreenParams", new Vector4(camera.pixelWidth, camera.pixelHeight, 0f, 0f));
            computeShader.SetVector("_FocalParams", focalData[0]);
            computeShader.SetVector("_CameraPos", new Vector4(
                camera.transform.position.x, camera.transform.position.y, camera.transform.position.z, globalScaleMultiplier));
            // float4 _FrustumPlanes[6] lives in the constant buffer, so bind via SetVectorArray.
            computeShader.SetVectorArray("_FrustumPlanes", frustumPlanes);
            computeShader.SetInt("_EnableFrustumCulling", enableFrustumCulling ? 1 : 0);
            computeShader.SetInt("_EnableDistanceLod", enableDistanceLod ? 1 : 0);
            computeShader.SetFloat("_LodNearDistance", lodNearDistance);
            computeShader.SetFloat("_MaxRenderDistance", maxRenderDistance);
            computeShader.SetFloat("_MinOpacityThreshold", 0.01f);
            computeShader.SetVector("_DynamicLightTint", new Vector4(
                dynamicLightTint.r, dynamicLightTint.g, dynamicLightTint.b, dynamicLightBlend));
            Vector3 sunDir = RenderSettings.sun != null ? -RenderSettings.sun.transform.forward : new Vector3(0.3f, 0.8f, 0.5f);
            computeShader.SetVector("_LightDir", new Vector4(sunDir.x, sunDir.y, sunDir.z, 1f));
            computeShader.SetVector("_PointLightPos", new Vector4(pointLightPos.x, pointLightPos.y, pointLightPos.z, pointLightRange));
            computeShader.SetVector("_PointLightColor", new Vector4(pointLightColor.r, pointLightColor.g, pointLightColor.b, pointLightColor.a));

            int preprocessGroups = Mathf.CeilToInt(splatCount / 64f);
            computeShader.Dispatch(preprocessKernel, preprocessGroups, 1, 1);

            int initGroups = Mathf.CeilToInt(paddedCount / 64f);
            computeShader.SetBuffer(initKernel, "_VisibleCounter", counterBuffer);
            computeShader.SetBuffer(initKernel, "_SortKeys", sortKeyBuffer);
            computeShader.SetBuffer(initKernel, "_SortIndices", sortIndexBuffer);
            computeShader.SetBuffer(initKernel, "_SortPayload", sortPayloadBuffer);
            computeShader.Dispatch(initKernel, initGroups, 1, 1);

            if (enableDepthSorting)
            {
                computeShader.SetBuffer(sortKernel, "_SortKeys", sortKeyBuffer);
                computeShader.SetBuffer(sortKernel, "_SortIndices", sortIndexBuffer);
                computeShader.SetBuffer(sortKernel, "_SortPayload", sortPayloadBuffer);

                int sortGroups = Mathf.CeilToInt(paddedCount / 256f);
                for (int stage = 2; stage <= paddedCount; stage <<= 1)
                {
                    for (int stride = stage >> 1; stride > 0; stride >>= 1)
                    {
                        computeShader.SetInt("_SortStage", stage);
                        computeShader.SetInt("_SortStride", stride);
                        computeShader.Dispatch(sortKernel, sortGroups, 1, 1);
                    }
                }
            }

            // Non-blocking readback of the visible count for HUD and culling stats.
            if (Application.isPlaying)
            {
                ComputeBuffer source = counterBuffer;
                AsyncGPUReadback.Request(source, sizeof(uint), 0, request =>
                {
                    if (source == counterBuffer && !request.hasError) lastGpuVisibleCount = (int)request.GetData<uint>()[0];
                });
            }

            propertyBlock.SetBuffer("_VisibleSplats", visibleBuffer);
            propertyBlock.SetBuffer("_SortIndices", sortIndexBuffer);
            propertyBlock.SetBuffer("_SortKeys", sortKeyBuffer);
            propertyBlock.SetInt("_VisibleCount", paddedCount);
            propertyBlock.SetInt("_TotalSplatCount", splatCount);
            propertyBlock.SetInt("_DebugMode", (int)debugMode);
            propertyBlock.SetFloat("_GlobalScale", globalScaleMultiplier);
            propertyBlock.SetFloat("_DepthWriteThreshold", depthWriteThreshold);
            propertyBlock.SetFloat("_EnableDepthWrite", enableDepthWrite ? 1f : 0f);
            propertyBlock.SetColor("_Color", dynamicLightTint);

            // The command buffer overload selects each pass explicitly on Unity 2022 LTS.
            if (drawCamera != camera)
            {
                DetachDraws();
                draws = new CommandBuffer { name = "Gaussian splats" };
                camera.AddCommandBuffer(CameraEvent.BeforeForwardAlpha, draws);
                drawCamera = camera;
            }
            draws.Clear();
            int vertexCount = paddedCount * 6;
            if (enableDepthWrite)
                draws.DrawProcedural(Matrix4x4.identity, splatMaterial, 0, MeshTopology.Triangles, vertexCount, 1, propertyBlock);
            draws.DrawProcedural(Matrix4x4.identity, splatMaterial, 1, MeshTopology.Triangles, vertexCount, 1, propertyBlock);
            if (debugMode == SplatDebugMode.ColliderOverlay && colliderLines != null)
                draws.DrawMesh(colliderLines, transform.localToWorldMatrix, splatMaterial, 0, 2);
        }

        private static void Release(ref ComputeBuffer buffer)
        {
            if (buffer != null)
            {
                buffer.Release();
                buffer = null;
            }
        }

        private static int NextPowerOfTwo(int value)
        {
            if (value <= 1)
            {
                return 1;
            }

            int power = 1;
            while (power < value)
            {
                power <<= 1;
                if (power <= 0)
                {
                    return 1 << 30;
                }
            }
            return power;
        }
    }
}
