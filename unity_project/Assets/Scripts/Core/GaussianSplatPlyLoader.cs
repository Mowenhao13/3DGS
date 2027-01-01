using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;

namespace CG3DGS.Core
{
    /// <summary>
    /// CPU-side Gaussian splat. Field layout is a hard contract shared with the GPU
    /// StructuredBuffer<GaussianSplatGPU> stride in GaussianSplatCompute.compute.
    /// Layout (16 floats = 64 bytes, sequential, no padding surprises):
    ///   float3 pos        (offset 0)   | float opacityLinear (offset 12)
    ///   float3 colorDC    (offset 16)  | float pad0          (offset 28)
    ///   float3 scaleLinear(offset 32)  | float pad1          (offset 44)
    ///   float4 rotQuat    (offset 48, xyzw = quaternion x,y,z,w)
    /// pad0 and pad1 are reserved for future packed SH coefficients and default to 0.
    /// </summary>
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    [Serializable]
    public struct GaussianSplatCPU
    {
        public Vector3 pos;
        public float opacityLinear;
        public Vector3 colorDC;
        public float pad0;
        public Vector3 scaleLinear;
        public float pad1;
        public Vector4 rotQuat;

        public const int kStrideBytes = 64;

        public static readonly int StrideBytes = Marshal.SizeOf(typeof(GaussianSplatCPU));

        public GaussianSplatCPU(Vector3 position, float opacity, Vector3 color, Vector3 scale, Vector4 rotation)
        {
            pos = position;
            opacityLinear = opacity;
            colorDC = color;
            pad0 = 0f;
            scaleLinear = scale;
            pad1 = 0f;
            rotQuat = rotation;
        }

        /// <summary>Color in linear space after SH degree 0 DC decode: 0.5 + SH_C0 * f_dc.</summary>
        public Color ColorLinear
        {
            get { return new Color(colorDC.x, colorDC.y, colorDC.z, opacityLinear); }
        }

        /// <summary>
        /// Evaluates SH degree 1 view-dependent color in linear space.
        /// sh1Rest must contain 9 floats per splat (3 channels x 3 rest coefficients),
        /// or null to fall back to DC only. dir is the unit direction from splat to camera.
        /// </summary>
        public Color EvaluateShDegree1(float[] sh1Rest, int splatIndex, Vector3 dir)
        {
            if (sh1Rest == null || sh1Rest.Length < (splatIndex + 1) * 9)
            {
                return ColorLinear;
            }

            const float SH_C0 = 0.28209479177387814347f;
            const float SH_C1 = 0.48860251190291992159f;
            int baseIndex = splatIndex * 9;
            float x = dir.x;
            float y = dir.y;
            float z = dir.z;

            float r = 0.5f + SH_C0 * colorDC.x
                      + SH_C1 * (-sh1Rest[baseIndex + 0] * y + sh1Rest[baseIndex + 1] * z - sh1Rest[baseIndex + 2] * x);
            float g = 0.5f + SH_C0 * colorDC.y
                      + SH_C1 * (-sh1Rest[baseIndex + 3] * y + sh1Rest[baseIndex + 4] * z - sh1Rest[baseIndex + 5] * x);
            float b = 0.5f + SH_C0 * colorDC.z
                      + SH_C1 * (-sh1Rest[baseIndex + 6] * y + sh1Rest[baseIndex + 7] * z - sh1Rest[baseIndex + 8] * x);
            return new Color(r, g, b, opacityLinear);
        }

        public override string ToString()
        {
            return string.Format(
                CultureInfo.InvariantCulture,
                "Splat(pos={0}, opacity={1:F3}, color={2}, scale={3}, rot={4})",
                pos, opacityLinear, colorDC, scaleLinear, rotQuat);
        }
    }

    /// <summary>
    /// Runtime loader for standard 3DGS PLY files (binary_little_endian 1.0 and ascii 1.0)
    /// with arbitrary property ordering. Applies the standard 3DGS activations:
    /// opacity = sigmoid(opacity), scale = exp(scale), rot = normalize(rot).
    /// </summary>
    public static class GaussianSplatPlyLoader
    {
        public const float SH_C0 = 0.28209479177387814347f;

        private enum PlyFormat
        {
            BinaryLittleEndian,
            Ascii
        }

        private sealed class PlyProperty
        {
            public string name;
            public string typeName;
            public int byteSize;
            public bool isFloat;
        }

        private sealed class PlyHeader
        {
            public PlyFormat format;
            public int vertexCount;
            public List<PlyProperty> properties = new List<PlyProperty>();
            public long dataOffset;
        }

        /// <summary>Extra per-splat channels populated during LoadPly (SH rest coeffs, optional).</summary>
        public sealed class LoadResult
        {
            public GaussianSplatCPU[] splats;
            public int shDegree;
            public float[] shRest;     // 45 floats per splat for SH3, 24 for SH2, 9 for SH1, 0 for SH0.
            public float[] normals;
        }

        /// <summary>Main entry point required by the shared contract.</summary>
        public static GaussianSplatCPU[] LoadPly(string filePath, out int shDegree)
        {
            LoadResult result = LoadPlyDetailed(filePath);
            shDegree = result.shDegree;
            return result.splats;
        }

        /// <summary>Detailed loader that also exposes raw SH rest coefficients and normals.</summary>
        public static LoadResult LoadPlyDetailed(string filePath)
        {
            if (string.IsNullOrEmpty(filePath) || !File.Exists(filePath))
            {
                throw new FileNotFoundException("Point cloud PLY not found", filePath);
            }

            byte[] bytes = File.ReadAllBytes(filePath);
            ParseHeader(bytes, out PlyHeader header);

            var splats = new GaussianSplatCPU[header.vertexCount];
            float[] shRest = null;
            int shDegree, restPerSplat;

            // Detect SH degree from f_rest_* count: deg 0 -> 0, deg 1 -> 9, deg 2 -> 24, deg 3 -> 45.
            int restPropertyCount = 0;
            for (int i = 0; i < header.properties.Count; i++)
            {
                if (header.properties[i].name.StartsWith("f_rest_", StringComparison.Ordinal))
                {
                    restPropertyCount++;
                }
            }

            if (restPropertyCount >= 45) { shDegree = 3; restPerSplat = 45; }
            else if (restPropertyCount >= 24) { shDegree = 2; restPerSplat = 24; }
            else if (restPropertyCount >= 9) { shDegree = 1; restPerSplat = 9; }
            else { shDegree = 0; restPerSplat = 0; }

            if (restPerSplat > 0)
            {
                shRest = new float[header.vertexCount * restPerSplat];
            }

            if (header.format == PlyFormat.BinaryLittleEndian)
            {
                LoadBinary(bytes, header, splats, shRest, restPerSplat);
            }
            else
            {
                LoadAscii(bytes, header, splats, shRest, restPerSplat);
            }

            var loadResult = new LoadResult();
            loadResult.splats = splats;
            loadResult.shDegree = restPerSplat > 0 ? shDegree : 0;
            loadResult.shRest = shRest;
            loadResult.normals = null;
            return loadResult;
        }

        private static void ParseHeader(byte[] bytes, out PlyHeader header)
        {
            header = new PlyHeader();
            int cursor = 0;
            string line;

            line = ReadLine(bytes, ref cursor);
            if (line == null || !line.Trim().Equals("ply", StringComparison.OrdinalIgnoreCase))
            {
                throw new FormatException("Not a PLY file: missing 'ply' magic line");
            }

            while ((line = ReadLine(bytes, ref cursor)) != null)
            {
                string trimmed = line.Trim();
                if (trimmed.Length == 0) continue;

                if (trimmed.StartsWith("comment", StringComparison.OrdinalIgnoreCase) ||
                    trimmed.StartsWith("obj_info", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                if (trimmed.StartsWith("format", StringComparison.OrdinalIgnoreCase))
                {
                    string[] parts = trimmed.Split(' ');
                    if (parts.Length >= 2)
                    {
                        string fmt = parts[1].ToLowerInvariant();
                        if (fmt == "binary_little_endian") header.format = PlyFormat.BinaryLittleEndian;
                        else if (fmt == "ascii") header.format = PlyFormat.Ascii;
                        else if (fmt == "binary_big_endian")
                        {
                            throw new NotSupportedException("PLY binary_big_endian is not supported; re-export as binary_little_endian");
                        }
                    }
                    continue;
                }

                if (trimmed.StartsWith("element", StringComparison.OrdinalIgnoreCase))
                {
                    string[] parts = trimmed.Split(' ');
                    if (parts.Length >= 3 && parts[1] == "vertex")
                    {
                        header.vertexCount = int.Parse(parts[2], CultureInfo.InvariantCulture);
                    }
                    continue;
                }

                if (trimmed.StartsWith("property", StringComparison.OrdinalIgnoreCase))
                {
                    string[] parts = trimmed.Split(' ');
                    if (parts.Length >= 3)
                    {
                        var prop = new PlyProperty();
                        prop.typeName = parts[1];
                        prop.name = parts[2];
                        prop.isFloat = prop.typeName == "float" || prop.typeName == "float32" || prop.typeName == "double";
                        prop.byteSize = SizeOfType(prop.typeName);
                        header.properties.Add(prop);
                    }
                    continue;
                }

                if (trimmed.StartsWith("end_header", StringComparison.OrdinalIgnoreCase))
                {
                    break;
                }
            }

            header.dataOffset = cursor;
            if (header.vertexCount <= 0)
            {
                throw new FormatException("PLY header is missing a valid 'element vertex N' declaration");
            }
        }

        private static string ReadLine(byte[] bytes, ref int cursor)
        {
            if (cursor >= bytes.Length) return null;
            int start = cursor;
            while (cursor < bytes.Length && bytes[cursor] != '\n')
            {
                cursor++;
            }

            int end = cursor;
            if (cursor < bytes.Length) cursor++; // skip '\n'
            if (end > start && bytes[end - 1] == '\r') end--;
            return Encoding.ASCII.GetString(bytes, start, end - start);
        }

        private static int SizeOfType(string typeName)
        {
            switch (typeName)
            {
                case "char":
                case "int8":
                case "uchar":
                case "uint8":
                    return 1;
                case "short":
                case "int16":
                case "ushort":
                case "uint16":
                    return 2;
                case "int":
                case "int32":
                case "uint":
                case "uint32":
                case "float":
                case "float32":
                    return 4;
                case "double":
                case "float64":
                    return 8;
                case "float32[3]":
                case "float[3]":
                    return 12;
                default:
                    throw new NotSupportedException("Unsupported PLY property type: " + typeName);
            }
        }

        private static void LoadBinary(byte[] bytes, PlyHeader header, GaussianSplatCPU[] splats, float[] shRest, int restPerSplat)
        {
            int stride = 0;
            for (int i = 0; i < header.properties.Count; i++)
            {
                stride += header.properties[i].byteSize;
            }

            long required = header.dataOffset + (long)header.vertexCount * stride;
            if (bytes.LongLength < required)
            {
                throw new FormatException(
                    "PLY vertex data truncated: expected " + required + " bytes, found " + bytes.LongLength);
            }

            // Cache property offsets once.
            int propertyCount = header.properties.Count;
            var offsets = new int[propertyCount];
            int acc = 0;
            for (int i = 0; i < propertyCount; i++)
            {
                offsets[i] = acc;
                acc += header.properties[i].byteSize;
            }

            int xIndex = -1, yIndex = -1, zIndex = -1;
            int dc0 = -1, dc1 = -1, dc2 = -1;
            int opacityIndex = -1;
            int s0 = -1, s1 = -1, s2 = -1;
            int r0 = -1, r1 = -1, r2 = -1, r3 = -1;
            var restIndices = new List<int>();

            for (int i = 0; i < propertyCount; i++)
            {
                string name = header.properties[i].name;
                switch (name)
                {
                    case "x": xIndex = i; break;
                    case "y": yIndex = i; break;
                    case "z": zIndex = i; break;
                    case "f_dc_0": dc0 = i; break;
                    case "f_dc_1": dc1 = i; break;
                    case "f_dc_2": dc2 = i; break;
                    case "opacity": opacityIndex = i; break;
                    case "scale_0": s0 = i; break;
                    case "scale_1": s1 = i; break;
                    case "scale_2": s2 = i; break;
                    case "rot_0": r0 = i; break;
                    case "rot_1": r1 = i; break;
                    case "rot_2": r2 = i; break;
                    case "rot_3": r3 = i; break;
                    default:
                        if (name.StartsWith("f_rest_", StringComparison.Ordinal))
                        {
                            restIndices.Add(i);
                        }
                        break;
                }
            }

            if (xIndex < 0 || yIndex < 0 || zIndex < 0 || opacityIndex < 0)
            {
                throw new FormatException("PLY is missing required 3DGS properties (x, y, z, opacity)");
            }

            restIndices.Sort(delegate (int a, int b)
            {
                int indexA = ParseRestIndex(header.properties[a].name);
                int indexB = ParseRestIndex(header.properties[b].name);
                return indexA.CompareTo(indexB);
            });
            if (restIndices.Count > restPerSplat && restPerSplat > 0)
            {
                restIndices.RemoveRange(restPerSplat, restIndices.Count - restPerSplat);
            }

            for (int v = 0; v < header.vertexCount; v++)
            {
                long baseOffset = header.dataOffset + (long)v * stride;
                int splatBase = (int)baseOffset;
                var splat = new GaussianSplatCPU();

                splat.pos = new Vector3(
                    ReadFloat(bytes, splatBase + offsets[xIndex]),
                    ReadFloat(bytes, splatBase + offsets[yIndex]),
                    ReadFloat(bytes, splatBase + offsets[zIndex]));

                if (dc0 >= 0 && dc1 >= 0 && dc2 >= 0)
                {
                    splat.colorDC = new Vector3(
                        ReadFloat(bytes, splatBase + offsets[dc0]),
                        ReadFloat(bytes, splatBase + offsets[dc1]),
                        ReadFloat(bytes, splatBase + offsets[dc2]));
                }

                splat.opacityLinear = Sigmoid(ReadFloat(bytes, splatBase + offsets[opacityIndex]));

                if (s0 >= 0 && s1 >= 0 && s2 >= 0)
                {
                    splat.scaleLinear = new Vector3(
                        Mathf.Exp(ReadFloat(bytes, splatBase + offsets[s0])),
                        Mathf.Exp(ReadFloat(bytes, splatBase + offsets[s1])),
                        Mathf.Exp(ReadFloat(bytes, splatBase + offsets[s2])));
                }
                else
                {
                    splat.scaleLinear = new Vector3(0.01f, 0.01f, 0.01f);
                }

                if (r0 >= 0 && r1 >= 0 && r2 >= 0 && r3 >= 0)
                {
                    // PLY stores (w, x, y, z); Unity quaternion fields are (x, y, z, w).
                    float qw = ReadFloat(bytes, splatBase + offsets[r0]);
                    float qx = ReadFloat(bytes, splatBase + offsets[r1]);
                    float qy = ReadFloat(bytes, splatBase + offsets[r2]);
                    float qz = ReadFloat(bytes, splatBase + offsets[r3]);
                    float len = Mathf.Sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                    if (len > 1e-12f)
                    {
                        qw /= len;
                        qx /= len;
                        qy /= len;
                        qz /= len;
                    }
                    else
                    {
                        qw = 1f; qx = 0f; qy = 0f; qz = 0f;
                    }
                    splat.rotQuat = new Vector4(qx, qy, qz, qw);
                }
                else
                {
                    splat.rotQuat = new Vector4(0f, 0f, 0f, 1f);
                }

                if (shRest != null && restIndices.Count > 0)
                {
                    int restBase = v * restPerSplat;
                    for (int r = 0; r < restIndices.Count; r++)
                    {
                        shRest[restBase + r] = ReadFloat(bytes, splatBase + offsets[restIndices[r]]);
                    }
                }

                splats[v] = splat;
            }
        }

        private static void LoadAscii(byte[] bytes, PlyHeader header, GaussianSplatCPU[] splats, float[] shRest, int restPerSplat)
        {
            string text = Encoding.ASCII.GetString(bytes, (int)header.dataOffset, bytes.Length - (int)header.dataOffset);
            string[] lines = text.Split(new char[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
            var tokens = new List<string>(64);

            int vertexLineIndex = 0;
            for (int i = 0; i < lines.Length && vertexLineIndex < header.vertexCount; i++)
            {
                string line = lines[i].Trim();
                if (line.Length == 0) continue;

                tokens.Clear();
                SplitTokens(line, tokens);
                if (tokens.Count < header.properties.Count)
                {
                    continue;
                }

                int v = vertexLineIndex++;
                var splat = new GaussianSplatCPU();
                for (int p = 0; p < header.properties.Count; p++)
                {
                    string value = tokens[p];
                    string name = header.properties[p].name;
                    float number = float.Parse(value, NumberStyles.Float, CultureInfo.InvariantCulture);

                    switch (name)
                    {
                        case "x": splat.pos.x = number; break;
                        case "y": splat.pos.y = number; break;
                        case "z": splat.pos.z = number; break;
                        case "f_dc_0": splat.colorDC.x = number; break;
                        case "f_dc_1": splat.colorDC.y = number; break;
                        case "f_dc_2": splat.colorDC.z = number; break;
                        case "opacity": splat.opacityLinear = Sigmoid(number); break;
                        case "scale_0": splat.scaleLinear.x = Mathf.Exp(number); break;
                        case "scale_1": splat.scaleLinear.y = Mathf.Exp(number); break;
                        case "scale_2": splat.scaleLinear.z = Mathf.Exp(number); break;
                        case "rot_0": splat.rotQuat.w = number; break;
                        case "rot_1": splat.rotQuat.x = number; break;
                        case "rot_2": splat.rotQuat.y = number; break;
                        case "rot_3": splat.rotQuat.z = number; break;
                        default:
                            if (shRest != null && name.StartsWith("f_rest_", StringComparison.Ordinal))
                            {
                                int restIndex = ParseRestIndex(name);
                                int channel = restIndex / 3;
                                int coeff = restIndex % 3;
                                if (channel < restPerSplat / 3)
                                {
                                    shRest[v * restPerSplat + channel * 3 + coeff] = number;
                                }
                            }
                            break;
                    }
                }

                NormalizeRotation(ref splat);
                splats[v] = splat;
            }
        }

        private static void NormalizeRotation(ref GaussianSplatCPU splat)
        {
            float qw = splat.rotQuat.w;
            float qx = splat.rotQuat.x;
            float qy = splat.rotQuat.y;
            float qz = splat.rotQuat.z;
            float len = Mathf.Sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            if (len > 1e-12f)
            {
                splat.rotQuat = new Vector4(qx / len, qy / len, qz / len, qw / len);
            }
            else
            {
                splat.rotQuat = new Vector4(0f, 0f, 0f, 1f);
            }
        }

        private static int ParseRestIndex(string name)
        {
            int underscore = name.LastIndexOf('_');
            if (underscore < 0) return 0;
            int parsed;
            if (int.TryParse(name.Substring(underscore + 1), NumberStyles.Integer, CultureInfo.InvariantCulture, out parsed))
            {
                return parsed;
            }
            return 0;
        }

        private static void SplitTokens(string line, List<string> tokens)
        {
            int start = 0;
            for (int i = 0; i <= line.Length; i++)
            {
                if (i == line.Length || line[i] == ' ' || line[i] == '\t')
                {
                    if (i > start) tokens.Add(line.Substring(start, i - start));
                    start = i + 1;
                }
            }
        }

        private static float ReadFloat(byte[] bytes, int offset)
        {
            if (offset + 4 > bytes.Length)
            {
                throw new FormatException("PLY vertex record out of bounds at byte offset " + offset);
            }

            return BitConverter.ToSingle(bytes, offset);
        }

        public static float Sigmoid(float x)
        {
            if (x >= 0f)
            {
                float z = Mathf.Exp(-x);
                return 1f / (1f + z);
            }
            else
            {
                float z = Mathf.Exp(x);
                return z / (1f + z);
            }
        }
    }
}
