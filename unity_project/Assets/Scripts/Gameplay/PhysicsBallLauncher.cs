// CG3DGS Track 3 - Physics Ball Launcher.
// Throws Blinn-Phong shaded rigidbody spheres that bounce and roll across the reconstructed
// 3DGS floor/steps (proxy_collider.obj MeshCollider) while casting real-time shadows.
// Each sphere uses a procedurally generated checker texture (echoing Assignment 0/3 software
// rasteriser checkerboards) tinted with a per-ball hue so the launch sequence is readable.
// No emojis.

using System.Collections.Generic;
using UnityEngine;

namespace CG3DGS.Gameplay
{
    public sealed class PhysicsBallLauncher : MonoBehaviour
    {
        [Header("Ball")]
        public float radius = 0.22f;
        public float mass = 1.2f;
        public float lifetime = 18.0f;
        public int maxLiveBalls = 12;
        public float upwardAssist = 1.4f;
        public float angularSpin = 4.0f;

        [Header("Checker Texture")]
        public int checkerSize = 64;
        public int checkerCells = 8;
        public Color checkerColorA = new Color(0.92f, 0.94f, 0.96f);
        public Color checkerColorB = new Color(0.16f, 0.22f, 0.34f);

        public int LiveBallCount => _live.Count;
        public Texture2D SharedCheckerTexture => _checker;
        public Material BallMaterial => _ballMaterial;

        readonly List<Rigidbody> _live = new List<Rigidbody>();
        PhysicMaterial _bounce;
        Texture2D _checker;
        Material _ballMaterial;

        void Awake()
        {
            _checker = BuildCheckerTexture();
            _bounce = new PhysicMaterial("BallBounce")
            {
                bounciness = 0.68f,
                dynamicFriction = 0.35f,
                staticFriction = 0.35f,
                bounceCombine = PhysicMaterialCombine.Maximum
            };
            Shader sh = Shader.Find("CG3DGS/CustomBlinnPhongShadow");
            if (sh != null)
            {
                _ballMaterial = new Material(sh);
                _ballMaterial.mainTexture = _checker;
                if (_ballMaterial.HasProperty("_Color")) _ballMaterial.color = Color.white;
            }
        }

        public Texture2D BuildCheckerTexture()
        {
            int size = Mathf.Max(8, checkerSize);
            int cells = Mathf.Max(2, checkerCells);
            Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false)
            {
                name = "ProceduralChecker",
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Repeat
            };
            Color[] px = new Color[size * size];
            int cell = Mathf.Max(1, size / cells);
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    bool even = ((x / cell) + (y / cell)) % 2 == 0;
                    px[y * size + x] = even ? checkerColorA : checkerColorB;
                }
            }
            tex.SetPixels(px);
            tex.Apply(false, false);
            return tex;
        }

        public Rigidbody LaunchFromCamera(Camera cam, float speed)
        {
            if (cam == null) return null;
            float hue = (Time.unscaledTime * 0.17f) % 1f;
            return SpawnBall(cam.transform.position + cam.transform.forward * (radius + 0.45f),
                cam.transform.forward * speed + Vector3.up * upwardAssist,
                Random.insideUnitSphere * angularSpin, Color.HSVToRGB(hue, 0.55f, 1f));
        }

        void Update()
        {
            _live.RemoveAll(ball => ball == null);
        }

        public Rigidbody SpawnBall(Vector3 position, Vector3 velocity, Vector3 spin, Color tint)
        {
            if (_live.Count >= Mathf.Max(1, maxLiveBalls))
            {
                Rigidbody oldest = _live[0];
                _live.RemoveAt(0);
                if (oldest != null) Destroy(oldest.gameObject);
            }

            GameObject go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            go.name = "PhysicsBall";
            go.transform.position = position;
            go.GetComponent<SphereCollider>().sharedMaterial = _bounce;
            go.transform.localScale = Vector3.one * (radius * 2f);
            go.tag = "PhysicsBall";

            Renderer r = go.GetComponent<Renderer>();
            if (r != null)
            {
                if (_ballMaterial != null) r.sharedMaterial = _ballMaterial;
                var block = new MaterialPropertyBlock();
                block.SetColor("_Color", tint);
                r.SetPropertyBlock(block);
                r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
                r.receiveShadows = true;
            }

            Rigidbody rb = go.AddComponent<Rigidbody>();
            rb.mass = mass;
            rb.interpolation = RigidbodyInterpolation.Interpolate;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            rb.velocity = velocity;
            rb.angularVelocity = spin;

            _live.Add(rb);
            Destroy(go, lifetime);
            return rb;
        }

        public void ClearBalls()
        {
            foreach (Rigidbody body in _live)
            {
                if (body == null) continue;
                body.gameObject.SetActive(false);
                Destroy(body.gameObject);
            }
            _live.Clear();
        }

        void OnDestroy()
        {
            ClearBalls();
            if (_bounce != null) Destroy(_bounce);
            if (_ballMaterial != null) Destroy(_ballMaterial);
            if (_checker != null) Destroy(_checker);
        }
    }
}
