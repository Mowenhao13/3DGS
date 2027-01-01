// CG3DGS Track 3 - Interactive Roaming Camera (First-Person walk / fly + Third-Person orbit).
// Implements the SYSU Computer Graphics camera-control showcase:
//   - Smooth first-person free-roam (WASD move, Q/E elevation, Shift sprint, right-mouse drag look, scroll zoom).
//   - Optional collision-aware ground walk on the proxy_collider.obj MeshCollider (CharacterController capsule).
//   - Tab toggles Third-Person Character Explorer orbit camera around a virtual explorer avatar.
// No emojis. Depends only on UnityEngine.

using UnityEngine;
using CG3DGS.Fusion;

namespace CG3DGS.Interaction
{
    public sealed class RoamingCameraController : MonoBehaviour
    {
        [Header("Movement")]
        public float moveSpeed = 1.20f;
        public float sprintMultiplier = 2.2f;
        public float elevationSpeed = 0.84f;
        public float smoothing = 12.0f;
        public float groundWalkHeight = 1.70f;
        public float stepOffset = 0.45f;
        public float capsuleRadius = 0.30f;

        [Header("Look")]
        public float mouseSensitivity = 1.35f;
        public float minPitch = -85f;
        public float maxPitch = 85f;

        [Header("Zoom")]
        public float baseFov = 34.70969f;
        public float zoomFovStep = 2f;
        public float minFov = 18f;
        public float maxFov = 80f;

        [Header("Third-Person Orbit")]
        public float orbitDistance = 5.0f;
        public float orbitMinDistance = 1.2f;
        public float orbitMaxDistance = 14.0f;
        public float orbitHeight = 1.6f;
        public float avatarEyeHeight = 1.62f;
        public float avatarWalkSpeed = 3.6f;

        [Header("Bindings")]
        public KeyCode toggleModeKey = KeyCode.Tab;
        public KeyCode sprintKey = KeyCode.LeftShift;
        public KeyCode elevateUpKey = KeyCode.E;
        public KeyCode elevateDownKey = KeyCode.Q;

        public bool ThirdPerson { get; private set; }
        public float CurrentFov => _targetFov;
        public string ModeLabel => ThirdPerson ? "第三人称环绕 (Third-Person Orbit)" : "第一人称漫游 (First-Person Roam)";
        public Vector3 Velocity { get; private set; }
        public Transform Avatar => _avatar ? _avatar.transform : null;
        public bool WalkModeActive => _groundWalkAvailable && !_flyOverride;
        public static bool ShowOverlay = false;

        Camera _camera;
        CharacterController _character;
        Transform _avatar;
        Renderer[] _avatarRenderers;
        Material _avatarMaterial;

        float _yaw;
        float _pitch = -8f;
        float _targetFov = 34.70969f;
        float _roll;
        Vector3 _moveInput;
        bool _rightDrag;
        Vector2 _lastMouse;
        float _orbitDistance;
        float _avatarYaw;
        bool _groundWalkAvailable;
        bool _flyOverride = true;
        float _verticalVelocity;

        public void SetFieldOfView(float degrees)
        {
            _targetFov = _camera.fieldOfView = Mathf.Clamp(degrees, minFov, maxFov);
        }

        public void ApplyInitialPose(Vector3 position, Vector3 euler)
        {
            if (ThirdPerson) ToggleMode();
            _rightDrag = false;
            var active = CG3DGS.Fusion.SceneFusionManager.Instance;
            string id = active != null ? active.ActiveSceneId : null;
            bool desk = SceneVariants.IsDesk(id);
            baseFov = SceneVariants.FieldOfView(id);
            moveSpeed = desk ? 0.26f : 1.20f;
            elevationSpeed = desk ? 0.22f : 0.84f;
            SetFieldOfView(baseFov);
            transform.position = position;
            _yaw = euler.y;
            _roll = Mathf.DeltaAngle(0f, euler.z);
            _pitch = Mathf.Clamp(Mathf.DeltaAngle(0f, euler.x), minPitch, maxPitch);
            _verticalVelocity = 0f;
            _moveInput = Vector3.zero;
            transform.rotation = Quaternion.Euler(_pitch, _yaw, _roll);
            if (_character != null)
            {
                bool wasEnabled = _character.enabled;
                _character.enabled = false;
                _character.transform.position = position - Vector3.up * groundWalkHeight * 0.5f;
                _character.enabled = wasEnabled;
            }
            SyncAvatarToCamera();
        }

        void Awake()
        {
            _camera = GetComponent<Camera>();
            if (_camera == null) _camera = gameObject.AddComponent<Camera>();
            _camera.nearClipPlane = 0.03f;
            _camera.farClipPlane = 2000f;
            _camera.fieldOfView = baseFov;
            _targetFov = baseFov;
            _orbitDistance = orbitDistance;
            EnsureAvatar();
            _avatarYaw = transform.eulerAngles.y;
            _yaw = transform.eulerAngles.y;
        }

        void Start()
        {
            // Register with the interaction hub so clicks and ball launches use this camera.
            if (SceneInteractionController.Instance != null)
                SceneInteractionController.Instance.RegisterCamera(this);
            ApplyThirdPersonVisibility();
            // Guarantee exactly one MainCamera so Camera.main is never ambiguous.
            if (_camera != null && Camera.main == null) _camera.tag = "MainCamera";
        }

        void Update()
        {
            BezierCameraRail rail = FindObjectOfType<BezierCameraRail>();
            if (rail != null && rail.TourActive) return;
            if (Input.GetKeyDown(toggleModeKey)) ToggleMode();
            HandleLook();
            HandleZoom();
            if (ThirdPerson) UpdateThirdPerson(); else UpdateFirstPerson();
            _camera.fieldOfView = Mathf.Lerp(_camera.fieldOfView, _targetFov, 1f - Mathf.Exp(-10f * Time.unscaledDeltaTime));
        }

        void HandleLook()
        {
            if (Input.GetMouseButtonDown(1))
            {
                _rightDrag = true;
                _lastMouse = Input.mousePosition;
            }
            if (!Input.GetMouseButton(1)) _rightDrag = false;
            if (_rightDrag)
            {
                Vector2 delta = (Vector2)Input.mousePosition - _lastMouse;
                _lastMouse = Input.mousePosition;
                float sens = mouseSensitivity * (_targetFov / Mathf.Max(1f, baseFov));
                _yaw += delta.x * sens * 0.12f;
                _pitch -= delta.y * sens * 0.12f;
                _pitch = Mathf.Clamp(_pitch, minPitch, maxPitch);
            }
            else if (ThirdPerson)
            {
                float diff = Mathf.DeltaAngle(_yaw, _avatarYaw);
                _yaw += diff * (1f - Mathf.Exp(-2.0f * Time.unscaledDeltaTime));
            }
        }

        void HandleZoom()
        {
            float wheel = Input.GetAxis("Mouse ScrollWheel");
            if (Mathf.Approximately(wheel, 0f)) return;
            if (ThirdPerson)
            {
                _orbitDistance = Mathf.Clamp(_orbitDistance * (1f - wheel * 0.9f), orbitMinDistance, orbitMaxDistance);
            }
            else
            {
                _targetFov = Mathf.Clamp(_targetFov - wheel * zoomFovStep * 10f, minFov, maxFov);
            }
        }

        Vector3 ReadMoveInput()
        {
            Vector3 fwd = Quaternion.Euler(0f, _yaw, 0f) * Vector3.forward;
            Vector3 right = Quaternion.Euler(0f, _yaw, 0f) * Vector3.right;
            Vector3 input = Vector3.zero;
            if (Input.GetKey(KeyCode.W)) input += fwd;
            if (Input.GetKey(KeyCode.S)) input -= fwd;
            if (Input.GetKey(KeyCode.D)) input += right;
            if (Input.GetKey(KeyCode.A)) input -= right;
            if (input.sqrMagnitude > 1f) input.Normalize();
            return input;
        }

        void UpdateFirstPerson()
        {
            Vector3 input = ReadMoveInput();
            float speed = moveSpeed * (Input.GetKey(sprintKey) ? sprintMultiplier : 1f);
            Vector3 desired = input * speed;
            if (!WalkModeActive)
            {
                if (Input.GetKey(elevateUpKey)) desired += Vector3.up * elevationSpeed;
                if (Input.GetKey(elevateDownKey)) desired -= Vector3.up * elevationSpeed;
            }

            _moveInput = Vector3.Lerp(_moveInput, desired, 1f - Mathf.Exp(-smoothing * Time.unscaledDeltaTime));
            Velocity = _moveInput;
            transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.Euler(_pitch, _yaw, _roll), 1f - Mathf.Exp(-18f * Time.unscaledDeltaTime));

            if (WalkModeActive)
            {
                if (_character == null) EnsureCharacterController(null);
                // Accumulate gravity once, then scale the whole velocity by dt exactly once.
                _verticalVelocity += Physics.gravity.y * Time.unscaledDeltaTime;
                CollisionFlags flags = _character.Move(new Vector3(_moveInput.x, _verticalVelocity, _moveInput.z) * Time.unscaledDeltaTime);
                if ((flags & CollisionFlags.Below) != 0) _verticalVelocity = -2f;
                if (_character.transform.position.y < -3f)
                {
                    _verticalVelocity = 0f;
                    _character.enabled = false;
                    _character.transform.position = new Vector3(_character.transform.position.x, 0.2f, _character.transform.position.z);
                    _character.enabled = true;
                }
                transform.position = _character.transform.position + Vector3.up * groundWalkHeight * 0.5f;
            }
            else
            {
                _verticalVelocity = 0f;
                transform.position += _moveInput * Time.unscaledDeltaTime;
            }
            SyncAvatarToCamera();
        }

        public void SetGroundWalkAvailable(bool available, Transform anchor)
        {
            _groundWalkAvailable = available;
            if (available) EnsureCharacterController(anchor);
        }

        public void ToggleFlyOverride()
        {
            _flyOverride = !_flyOverride;
            if (!_flyOverride && _character != null)
                _character.transform.position = transform.position - Vector3.up * groundWalkHeight * 0.5f;
        }

        void EnsureCharacterController(Transform anchor)
        {
            if (_character != null) return;
            GameObject go = new GameObject("PlayerCollider");
            if (anchor != null) go.transform.SetParent(anchor, true);
            go.transform.position = transform.position - Vector3.up * groundWalkHeight * 0.5f;
            CharacterController cc = go.AddComponent<CharacterController>();
            cc.height = groundWalkHeight;
            cc.radius = capsuleRadius;
            cc.center = new Vector3(0f, groundWalkHeight * 0.5f, 0f);
            cc.stepOffset = stepOffset;
            cc.skinWidth = 0.03f;
            cc.minMoveDistance = 0.001f;
            _character = cc;
        }

        void UpdateThirdPerson()
        {
            Vector3 input = ReadMoveInput();
            float speed = avatarWalkSpeed * (Input.GetKey(sprintKey) ? sprintMultiplier : 1f);
            _moveInput = Vector3.Lerp(_moveInput, input * speed, 1f - Mathf.Exp(-smoothing * Time.unscaledDeltaTime));
            Velocity = _moveInput;
            if (_avatar == null) return;

            if (_character != null && WalkModeActive)
            {
                _verticalVelocity += Physics.gravity.y * Time.unscaledDeltaTime;
                CollisionFlags flags = _character.Move(new Vector3(_moveInput.x, _verticalVelocity, _moveInput.z) * Time.unscaledDeltaTime);
                if ((flags & CollisionFlags.Below) != 0) _verticalVelocity = -2f;
                _avatar.position = _character.transform.position + Vector3.up * groundWalkHeight * 0.5f;
            }
            else
            {
                _verticalVelocity = 0f;
                _avatar.position += _moveInput * Time.unscaledDeltaTime;
            }
            if (_moveInput.sqrMagnitude > 0.01f)
            {
                _avatarYaw = Mathf.Atan2(_moveInput.x, _moveInput.z) * Mathf.Rad2Deg;
                _avatar.rotation = Quaternion.Slerp(_avatar.rotation, Quaternion.Euler(0f, _avatarYaw, 0f), 1f - Mathf.Exp(-10f * Time.unscaledDeltaTime));
            }
            Vector3 pivot = _avatar.position + Vector3.up * avatarEyeHeight;
            Quaternion orbitRot = Quaternion.Euler(_pitch, _yaw, _roll);
            Vector3 desiredPos = pivot - orbitRot * Vector3.forward * _orbitDistance + Vector3.up * (orbitHeight - avatarEyeHeight);
            Vector3 toCam = desiredPos - pivot;
            if (toCam.sqrMagnitude > 0.0001f && Physics.Raycast(pivot, toCam.normalized, out RaycastHit hit, toCam.magnitude, ~0, QueryTriggerInteraction.Ignore))
                desiredPos = pivot + toCam.normalized * Mathf.Max(0.2f, hit.distance - 0.15f);
            transform.position = Vector3.Lerp(transform.position, desiredPos, 1f - Mathf.Exp(-14f * Time.unscaledDeltaTime));
            Vector3 look = pivot - transform.position;
            if (look.sqrMagnitude > 0.0001f)
                transform.rotation = Quaternion.Slerp(transform.rotation, Quaternion.LookRotation(look, Vector3.up), 1f - Mathf.Exp(-14f * Time.unscaledDeltaTime));
        }

        public void ToggleMode()
        {
            ThirdPerson = !ThirdPerson;
            _orbitDistance = orbitDistance;
            ApplyThirdPersonVisibility();
            if (!ThirdPerson && _avatar != null)
                transform.position = _avatar.position + Vector3.up * avatarEyeHeight;
        }

        void ApplyThirdPersonVisibility()
        {
            if (_avatarRenderers == null) return;
            for (int i = 0; i < _avatarRenderers.Length; i++)
                if (_avatarRenderers[i] != null) _avatarRenderers[i].enabled = ThirdPerson;
        }

        void EnsureAvatar()
        {
            if (_avatar != null) return;
            GameObject go = GameObject.Find("ExplorerAvatar");
            if (go == null)
            {
                go = GameObject.CreatePrimitive(PrimitiveType.Capsule);
                go.name = "ExplorerAvatar";
                Collider col = go.GetComponent<Collider>();
                if (col != null) Destroy(col);
                Renderer r = go.GetComponent<Renderer>();
                Shader sh = Shader.Find("CG3DGS/CustomBlinnPhongShadow");
                if (r != null && sh != null)
                {
                    _avatarMaterial = new Material(sh);
                    _avatarMaterial.color = new Color(0.95f, 0.62f, 0.20f);
                    r.sharedMaterial = _avatarMaterial;
                }
            }
            _avatar = go.transform;
            _avatarRenderers = go.GetComponentsInChildren<Renderer>(true);
        }

        void SyncAvatarToCamera()
        {
            if (_avatar == null) return;
            _avatar.position = transform.position - Vector3.up * avatarEyeHeight;
            _avatar.rotation = Quaternion.Euler(0f, _yaw, 0f);
        }

        void OnDestroy()
        {
            if (_avatarMaterial != null) Destroy(_avatarMaterial);
        }

        void OnGUI()
        {
            if (!ShowOverlay) return;
            GUI.Label(new Rect(12, Screen.height - 30, 640, 22),
                "R 复位 | B 沿拍摄路线漫游 | V 道具 | H 面板 | 1/2 等点优化 | 3/4 高清 | 5/6 原版 | T 切档");
        }
    }
}
