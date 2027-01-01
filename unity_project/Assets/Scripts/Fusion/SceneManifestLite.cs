// CG3DGS Track 3 - StreamingAssets scene manifest lite parser.
// The canonical contract type is CG3DGS.Core.SceneManifestData (LoadFromJson / LoadSceneFolder /
// LoadSceneIndex). Track 3 additionally parses the same scene_manifest.json text into this
// framework-independent shape so gameplay code never depends on the exact C# array types chosen by
// the Core implementation, and so jagged arrays such as "beacons": [[x,y,z], ...] parse reliably.
// No emojis.

using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;
using UnityEngine;

namespace CG3DGS.Fusion
{
    // Slots are ordered by detail tier, then by physical location. Unknown
    // folders keep their normal discovery order and never share a world.
    internal static class SceneVariants
    {
        static readonly string[] Slots =
        {
            "sysu_courtyard_bench", "sysu_indoor_desk",
            "hq_courtyard", "hq_desk",
            "original_courtyard", "original_desk"
        };

        public static void Prioritize(List<string> ids)
        {
            for (int i = Slots.Length - 1; i >= 0; --i)
                if (ids.Remove(Slots[i])) ids.Insert(0, Slots[i]);
        }

        public static string Slot(int index) => Slots[index];
        static int Index(string id) => System.Array.IndexOf(Slots, id);
        public static bool IsDesk(string id) => Index(id) % 2 == 1;
        public static bool IsCourtyard(string id) => Index(id) % 2 == 0;
        public static float FieldOfView(string id) => IsDesk(id) ? 34.6488f : 34.70969f;

        public static bool SamePlace(string from, string to)
        {
            int a = Index(from), b = Index(to);
            return a >= 0 && b >= 0 && a % 2 == b % 2;
        }

        public static string NextTier(string id)
        {
            int index = Index(id);
            return index < 0 ? null : Slots[(index + 2) % Slots.Length];
        }

        public static string Label(SceneManifestLite manifest)
        {
            if (manifest == null) return "-";
            int index = Index(manifest.scene_id);
            if (index < 0) return manifest.scene_id;
            return "[" + (index + 1) + "] " + manifest.display_name;
        }
    }

    public sealed class SceneManifestLite
    {
        public string scene_id = "";
        public string display_name = "";
        public string coordinate_frame = "unity_yup_leveled";
        public int splat_count;
        public int sh_degree = 3;
        public string ply_file = "point_cloud.ply";
        public string collider_obj_file = "proxy_collider.obj";
        public Vector3 bounds_min = new Vector3(-8f, 0f, -8f);
        public Vector3 bounds_max = new Vector3(8f, 4f, 8f);
        public Vector3 default_camera_pos = new Vector3(6f, 2.5f, 6f);
        public Vector3 default_camera_euler = new Vector3(12f, 215f, 0f);
        public Vector3 light_dir_euler = new Vector3(48f, 52f, 0f);
        public Vector3[] beacons = new Vector3[0];
        public string raw_json = "";

        public bool HasBeacons => beacons != null && beacons.Length > 0;

        public static SceneManifestLite Parse(string json)
        {
            SceneManifestLite m = new SceneManifestLite();
            if (string.IsNullOrEmpty(json)) return m;
            m.raw_json = json;
            m.scene_id = StringValue(json, "scene_id", m.scene_id);
            m.display_name = StringValue(json, "display_name", m.display_name);
            m.coordinate_frame = StringValue(json, "coordinate_frame", m.coordinate_frame);
            m.splat_count = IntValue(json, "splat_count", m.splat_count);
            m.sh_degree = IntValue(json, "sh_degree", m.sh_degree);
            m.ply_file = StringValue(json, "ply_file", m.ply_file);
            m.collider_obj_file = StringValue(json, "collider_obj_file", m.collider_obj_file);
            m.bounds_min = Vec3Value(json, "bounds_min", m.bounds_min);
            m.bounds_max = Vec3Value(json, "bounds_max", m.bounds_max);
            m.default_camera_pos = Vec3Value(json, "default_camera_pos", m.default_camera_pos);
            m.default_camera_euler = Vec3Value(json, "default_camera_euler", m.default_camera_euler);
            m.light_dir_euler = Vec3Value(json, "light_dir_euler", m.light_dir_euler);
            m.beacons = BeaconsValue(json);
            return m;
        }

        public static SceneManifestLite LoadSceneFolder(string sceneDir)
        {
            string path = System.IO.Path.Combine(sceneDir, "scene_manifest.json");
            if (!System.IO.File.Exists(path))
            {
                SceneManifestLite fallback = new SceneManifestLite();
                fallback.scene_id = System.IO.Path.GetFileName(sceneDir);
                fallback.display_name = fallback.scene_id;
                return fallback;
            }
            SceneManifestLite parsed = Parse(System.IO.File.ReadAllText(path));
            if (string.IsNullOrEmpty(parsed.scene_id))
                parsed.scene_id = System.IO.Path.GetFileName(sceneDir);
            return parsed;
        }

        /// <summary>Rebuilds beacons for a freshly swapped scene (used by SceneFusionManager).</summary>
        public static SceneManifestLite FromJsonText(string json, string fallbackSceneId)
        {
            SceneManifestLite m = Parse(json);
            if (string.IsNullOrEmpty(m.scene_id)) m.scene_id = fallbackSceneId ?? "";
            return m;
        }

        static string StringValue(string json, string key, string fallback)
        {
            Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*\"([^\"]*)\"");
            return m.Success ? m.Groups[1].Value : fallback;
        }

        static int IntValue(string json, string key, int fallback)
        {
            Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*(-?\\d+)");
            if (!m.Success) return fallback;
            int v;
            return int.TryParse(m.Groups[1].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out v) ? v : fallback;
        }

        static Vector3 Vec3Value(string json, string key, Vector3 fallback)
        {
            float[] vals = FloatArray(json, key, 3);
            if (vals == null || vals.Length < 3) return fallback;
            return new Vector3(vals[0], vals[1], vals[2]);
        }

        // Returns the numbers of the bracketed array that directly follows "key": [ ... ].
        static float[] FloatArray(string json, string key, int expected)
        {
            Match header = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*\\[");
            if (!header.Success) return null;
            int depth = 0;
            int start = -1;
            for (int i = header.Index + header.Length - 1; i < json.Length; i++)
            {
                char c = json[i];
                if (c == (char)0x5B)
                {
                    if (depth == 0) start = i;
                    depth++;
                }
                else if (c == (char)0x5D)
                {
                    depth--;
                    if (depth == 0 && start >= 0)
                    {
                        string body = json.Substring(start + 1, i - start - 1);
                        List<float> nums = new List<float>();
                        foreach (Match nm in Regex.Matches(body, "-?\\d+(?:\\.\\d+)?(?:[eE][-+]?\\d+)?"))
                        {
                            float v;
                            if (float.TryParse(nm.Value, NumberStyles.Float, CultureInfo.InvariantCulture, out v))
                                nums.Add(v);
                        }
                        if (nums.Count < expected) return null;
                        return nums.ToArray();
                    }
                }
            }
            return null;
        }

        static Vector3[] BeaconsValue(string json)
        {
            float[] nums = FloatArray(json, "beacons", 3);
            if (nums == null) return new Vector3[0];
            int count = nums.Length / 3;
            Vector3[] result = new Vector3[count];
            for (int i = 0; i < count; i++)
                result[i] = new Vector3(nums[i * 3], nums[i * 3 + 1], nums[i * 3 + 2]);
            return result;
        }
    }
}
