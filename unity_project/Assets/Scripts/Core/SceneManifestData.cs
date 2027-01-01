using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace CG3DGS.Core
{
    /// <summary>
    /// Serialization model for StreamingAssets/Scenes/<scene_id>/scene_manifest.json.
    /// Parsed with hand-rolled JSON decoding so the runtime has zero dependency on
    /// UnityEngine.JsonUtility attribute quirks and works in both Editor and Player.
    /// </summary>
    [Serializable]
    public sealed class SceneManifestData
    {
        public string sceneId = string.Empty;
        public string displayName = string.Empty;
        public string coordinateFrame = "unity_yup_leveled";
        public int splatCount;
        public int shDegree;
        public string plyFile = "point_cloud.ply";
        public string colliderObjFile = "proxy_collider.obj";
        public Vector3 boundsMin = Vector3.zero;
        public Vector3 boundsMax = Vector3.zero;
        public Vector3 defaultCameraPos = Vector3.zero;
        public Vector3 defaultCameraEuler = Vector3.zero;
        public List<Vector3> beacons = new List<Vector3>();
        public Vector3 lightDirEuler = Vector3.zero;

        public string Description { get; private set; } = string.Empty;
        public Color SunlightColor { get; private set; } = new Color(1f, 0.94f, 0.82f, 1f);
        public Color AmbientColor { get; private set; } = new Color(0.45f, 0.5f, 0.58f, 1f);

        /// <summary>Scene folder that owns this manifest (set by LoadSceneFolder / LoadSceneIndex).</summary>
        [NonSerialized] public string SourceDirectory;

        /// <summary>Absolute path to the point cloud PLY inside the scene folder.</summary>
        public string PlyPath
        {
            get { return SourceDirectory == null ? plyFile : Path.Combine(SourceDirectory, plyFile); }
        }

        /// <summary>Absolute path to the proxy collider OBJ inside the scene folder.</summary>
        public string ColliderObjPath
        {
            get { return SourceDirectory == null ? colliderObjFile : Path.Combine(SourceDirectory, colliderObjFile); }
        }

        public Vector3 BoundsCenter
        {
            get { return (boundsMin + boundsMax) * 0.5f; }
        }

        public Vector3 BoundsSize
        {
            get { return boundsMax - boundsMin; }
        }

        public static SceneManifestData LoadFromJson(string json)
        {
            if (string.IsNullOrEmpty(json))
            {
                throw new ArgumentException("scene_manifest.json content is null or empty");
            }

            var manifest = new SceneManifestData();
            var node = MiniJson.Parse(json) as Dictionary<string, object>;
            if (node == null)
            {
                throw new FormatException("scene_manifest.json root must be a JSON object");
            }

            string text;
            if (TryGetString(node, "scene_id", out text)) manifest.sceneId = text;
            if (TryGetString(node, "display_name", out text)) manifest.displayName = text;
            if (TryGetString(node, "coordinate_frame", out text)) manifest.coordinateFrame = text;
            if (TryGetString(node, "ply_file", out text)) manifest.plyFile = text;
            if (TryGetString(node, "collider_obj_file", out text)) manifest.colliderObjFile = text;
            if (TryGetString(node, "description", out text)) manifest.Description = text;

            double number;
            if (TryGetNumber(node, "splat_count", out number)) manifest.splatCount = (int)number;
            if (TryGetNumber(node, "sh_degree", out number)) manifest.shDegree = (int)number;

            Vector3 vec;
            if (TryGetVector3(node, "bounds_min", out vec)) manifest.boundsMin = vec;
            if (TryGetVector3(node, "bounds_max", out vec)) manifest.boundsMax = vec;
            if (TryGetVector3(node, "default_camera_pos", out vec)) manifest.defaultCameraPos = vec;
            if (TryGetVector3(node, "default_camera_euler", out vec)) manifest.defaultCameraEuler = vec;
            if (TryGetVector3(node, "light_dir_euler", out vec)) manifest.lightDirEuler = vec;

            object raw;
            if (node.TryGetValue("beacons", out raw))
            {
                var beaconList = raw as List<object>;
                if (beaconList != null)
                {
                    manifest.beacons = new List<Vector3>(beaconList.Count);
                    for (int i = 0; i < beaconList.Count; i++)
                    {
                        Vector3 beacon;
                        if (TryReadVector3Value(beaconList[i], out beacon))
                        {
                            manifest.beacons.Add(beacon);
                        }
                    }
                }
            }

            Color color;
            if (TryGetColor(node, "sunlight_color", out color)) manifest.SunlightColor = color;
            if (TryGetColor(node, "ambient_color", out color)) manifest.AmbientColor = color;

            return manifest;
        }

        public static SceneManifestData LoadSceneFolder(string sceneDir)
        {
            if (string.IsNullOrEmpty(sceneDir))
            {
                throw new ArgumentException("Scene directory is null or empty");
            }

            string manifestPath = Path.Combine(sceneDir, "scene_manifest.json");
            if (!File.Exists(manifestPath))
            {
                throw new FileNotFoundException("scene_manifest.json not found", manifestPath);
            }

            string json = File.ReadAllText(manifestPath);
            SceneManifestData manifest = LoadFromJson(json);
            manifest.SourceDirectory = sceneDir;
            if (string.IsNullOrEmpty(manifest.sceneId))
            {
                manifest.sceneId = new DirectoryInfo(sceneDir).Name;
            }
            return manifest;
        }

        /// <summary>Loads every scene folder referenced by scenes_index.json under scenesRoot.</summary>
        public static List<SceneManifestData> LoadSceneIndex(string scenesRoot)
        {
            var result = new List<SceneManifestData>();
            if (string.IsNullOrEmpty(scenesRoot) || !Directory.Exists(scenesRoot))
            {
                return result;
            }

            string indexPath = Path.Combine(scenesRoot, "scenes_index.json");
            List<string> sceneIds = new List<string>();
            if (File.Exists(indexPath))
            {
                var node = MiniJson.Parse(File.ReadAllText(indexPath)) as Dictionary<string, object>;
                object raw;
                if (node != null && node.TryGetValue("scenes", out raw))
                {
                    var list = raw as List<object>;
                    if (list != null)
                    {
                        for (int i = 0; i < list.Count; i++)
                        {
                            string id = list[i] as string;
                            if (!string.IsNullOrEmpty(id)) sceneIds.Add(id);
                        }
                    }
                }
            }

            if (sceneIds.Count == 0)
            {
                // Fallback: discover scene folders that contain a manifest.
                var dirs = Directory.GetDirectories(scenesRoot);
                for (int i = 0; i < dirs.Length; i++)
                {
                    if (File.Exists(Path.Combine(dirs[i], "scene_manifest.json")))
                    {
                        sceneIds.Add(Path.GetFileName(dirs[i]));
                    }
                }
            }

            for (int i = 0; i < sceneIds.Count; i++)
            {
                string sceneDir = Path.Combine(scenesRoot, sceneIds[i]);
                if (!File.Exists(Path.Combine(sceneDir, "scene_manifest.json")))
                {
                    continue;
                }
                try
                {
                    result.Add(LoadSceneFolder(sceneDir));
                }
                catch (Exception)
                {
                    // Skip malformed scene folders so one bad scene never blocks boot.
                }
            }

            return result;
        }

        private static bool TryGetString(Dictionary<string, object> node, string key, out string value)
        {
            value = null;
            object raw;
            if (node != null && node.TryGetValue(key, out raw) && raw is string)
            {
                value = (string)raw;
                return true;
            }
            return false;
        }

        private static bool TryGetNumber(Dictionary<string, object> node, string key, out double value)
        {
            value = 0.0;
            object raw;
            if (node != null && node.TryGetValue(key, out raw))
            {
                if (raw is double) { value = (double)raw; return true; }
                if (raw is float) { value = (float)raw; return true; }
                if (raw is int) { value = (int)raw; return true; }
                if (raw is long) { value = (long)raw; return true; }
            }
            return false;
        }

        private static bool TryGetVector3(Dictionary<string, object> node, string key, out Vector3 value)
        {
            value = Vector3.zero;
            object raw;
            if (node != null && node.TryGetValue(key, out raw))
            {
                return TryReadVector3Value(raw, out value);
            }
            return false;
        }

        private static bool TryReadVector3Value(object raw, out Vector3 value)
        {
            value = Vector3.zero;
            var list = raw as List<object>;
            if (list == null || list.Count < 3)
            {
                return false;
            }

            float x, y, z;
            if (!TryToFloat(list[0], out x) || !TryToFloat(list[1], out y) || !TryToFloat(list[2], out z))
            {
                return false;
            }

            value = new Vector3(x, y, z);
            return true;
        }

        private static bool TryGetColor(Dictionary<string, object> node, string key, out Color value)
        {
            value = Color.clear;
            object raw;
            if (node == null || !node.TryGetValue(key, out raw))
            {
                return false;
            }

            var list = raw as List<object>;
            if (list == null || list.Count < 3)
            {
                return false;
            }

            float r, g, b;
            if (!TryToFloat(list[0], out r) || !TryToFloat(list[1], out g) || !TryToFloat(list[2], out b))
            {
                return false;
            }

            float a = 1f;
            if (list.Count >= 4) TryToFloat(list[3], out a);
            value = new Color(r, g, b, a);
            return true;
        }

        private static bool TryToFloat(object raw, out float value)
        {
            if (raw is double) { value = (float)(double)raw; return true; }
            if (raw is float) { value = (float)raw; return true; }
            if (raw is int) { value = (int)raw; return true; }
            if (raw is long) { value = (long)raw; return true; }
            value = 0f;
            return false;
        }
    }
}
