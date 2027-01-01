using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

namespace CG3DGS.Core
{
    /// <summary>
    /// Runtime Wavefront OBJ loader used for the proxy_collider.obj that accompanies each
    /// 3DGS scene. Parses v, vn, vt and f records. Faces with 4+ vertices are
    /// fan-triangulated. Vertex positions are de-duplicated so the resulting mesh can be
    /// used both for MeshCollider collision and for real-time shadow catching.
    /// </summary>
    public static class ObjMeshRuntimeLoader
    {
        public static Mesh LoadObjMesh(string filePath)
        {
            if (string.IsNullOrEmpty(filePath) || !File.Exists(filePath))
            {
                throw new FileNotFoundException("OBJ mesh not found", filePath);
            }

            string[] lines = File.ReadAllLines(filePath);
            return LoadObjMeshFromLines(lines, Path.GetFileNameWithoutExtension(filePath));
        }

        /// <summary>Builds a Mesh from OBJ text lines; exposed for tests and in-memory assets.</summary>
        public static Mesh LoadObjMeshFromLines(string[] lines, string meshName)
        {
            var positions = new List<Vector3>(4096);
            var normals = new List<Vector3>(4096);
            var uvs = new List<Vector2>(4096);

            // Raw triangle soup keys before de-duplication.
            var triangles = new List<int>(positions.Capacity * 2);
            var vertexLookup = new Dictionary<string, int>(4096);
            var finalPositions = new List<Vector3>(4096);
            var finalNormals = new List<Vector3>(4096);
            var finalUvs = new List<Vector2>(4096);

            for (int i = 0; i < lines.Length; i++)
            {
                string line = lines[i].Trim();
                if (line.Length == 0 || line[0] == '#') continue;

                string[] parts = line.Split(new char[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 0) continue;

                string keyword = parts[0].ToLowerInvariant();
                switch (keyword)
                {
                    case "v":
                        if (parts.Length >= 4)
                        {
                            positions.Add(new Vector3(
                                ParseFloat(parts[1]), ParseFloat(parts[2]), ParseFloat(parts[3])));
                        }
                        break;

                    case "vn":
                        if (parts.Length >= 4)
                        {
                            Vector3 n = new Vector3(
                                ParseFloat(parts[1]), ParseFloat(parts[2]), ParseFloat(parts[3]));
                            float len = n.magnitude;
                            normals.Add(len > 1e-12f ? n / len : Vector3.up);
                        }
                        break;

                    case "vt":
                        if (parts.Length >= 3)
                        {
                            uvs.Add(new Vector2(ParseFloat(parts[1]), ParseFloat(parts[2])));
                        }
                        break;

                    case "f":
                        ParseFace(parts, positions, normals, uvs, triangles, vertexLookup,
                            finalPositions, finalNormals, finalUvs);
                        break;
                }
            }

            if (finalPositions.Count == 0)
            {
                throw new FormatException("OBJ mesh contains no faces: " + meshName);
            }

            var mesh = new Mesh();
            mesh.name = string.IsNullOrEmpty(meshName) ? "ProxyCollider" : meshName;
            mesh.indexFormat = finalPositions.Count > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16;
            mesh.SetVertices(finalPositions);
            mesh.SetTriangles(triangles.ToArray(), 0, calculateBounds: true);
            if (finalNormals.Count == finalPositions.Count && HasAnyNonZeroNormal(finalNormals))
            {
                mesh.SetNormals(finalNormals);
            }
            else
            {
                mesh.RecalculateNormals();
            }
            if (finalUvs.Count == finalPositions.Count)
            {
                mesh.SetUVs(0, finalUvs);
            }
            mesh.RecalculateBounds();
            mesh.UploadMeshData(false);
            return mesh;
        }

        private static bool HasAnyNonZeroNormal(List<Vector3> normalList)
        {
            for (int i = 0; i < normalList.Count; i++)
            {
                if (normalList[i].sqrMagnitude > 1e-12f) return true;
            }
            return false;
        }

        private static void ParseFace(
            string[] parts,
            List<Vector3> positions,
            List<Vector3> normals,
            List<Vector2> uvs,
            List<int> triangles,
            Dictionary<string, int> vertexLookup,
            List<Vector3> finalPositions,
            List<Vector3> finalNormals,
            List<Vector2> finalUvs)
        {
            if (parts.Length < 4) return;

            int cornerCount = parts.Length - 1;
            var cornerIndices = new int[cornerCount];
            for (int c = 0; c < cornerCount; c++)
            {
                cornerIndices[c] = ResolveCorner(
                    parts[c + 1], positions, normals, uvs, vertexLookup,
                    finalPositions, finalNormals, finalUvs);
            }

            // Fan triangulation: (0, i, i+1) for i in [1, cornerCount-2].
            for (int i = 1; i + 1 < cornerCount; i++)
            {
                int a = cornerIndices[0];
                int b = cornerIndices[i];
                int c = cornerIndices[i + 1];
                if (a >= 0 && b >= 0 && c >= 0 && a != b && b != c && a != c)
                {
                    triangles.Add(a);
                    triangles.Add(b);
                    triangles.Add(c);
                }
            }
        }

        private static int ResolveCorner(
            string token,
            List<Vector3> positions,
            List<Vector3> normals,
            List<Vector2> uvs,
            Dictionary<string, int> vertexLookup,
            List<Vector3> finalPositions,
            List<Vector3> finalNormals,
            List<Vector2> finalUvs)
        {
            int existing;
            if (vertexLookup.TryGetValue(token, out existing))
            {
                return existing;
            }

            string[] components = token.Split('/');
            int positionIndex = ResolveIndex(components[0], positions.Count);
            if (positionIndex < 0)
            {
                return -1;
            }

            int normalIndex = -1;
            int uvIndex = -1;
            if (components.Length >= 3)
            {
                if (components[1].Length > 0) uvIndex = ResolveIndex(components[1], uvs.Count);
                if (components[2].Length > 0) normalIndex = ResolveIndex(components[2], normals.Count);
            }
            else if (components.Length == 2 && components[1].Length > 0)
            {
                uvIndex = ResolveIndex(components[1], uvs.Count);
            }

            int newIndex = finalPositions.Count;
            finalPositions.Add(positions[positionIndex]);
            finalNormals.Add(normalIndex >= 0 ? normals[normalIndex] : Vector3.zero);
            finalUvs.Add(uvIndex >= 0 ? uvs[uvIndex] : Vector2.zero);
            vertexLookup[token] = newIndex;
            return newIndex;
        }

        private static int ResolveIndex(string rawIndex, int count)
        {
            if (string.IsNullOrEmpty(rawIndex)) return -1;
            int parsed;
            if (!int.TryParse(rawIndex, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsed))
            {
                return -1;
            }

            if (parsed > 0) return parsed - 1;
            if (parsed < 0) return count + parsed;
            return -1;
        }

        private static float ParseFloat(string token)
        {
            float value;
            if (float.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out value))
            {
                return value;
            }
            return 0f;
        }
    }
}
