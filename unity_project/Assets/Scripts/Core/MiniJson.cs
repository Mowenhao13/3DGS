using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace CG3DGS.Core
{
    /// <summary>
    /// Minimal recursive-descent JSON parser used to read scene_manifest.json and
    /// scenes_index.json at runtime without extra packages. Produces
    /// Dictionary<string, object>, List<object>, string, double, bool or null.
    /// </summary>
    public static class MiniJson
    {
        public static object Parse(string json)
        {
            if (string.IsNullOrEmpty(json))
            {
                throw new ArgumentException("JSON input is null or empty");
            }

            int index = 0;
            object value = ParseValue(json, ref index);
            SkipWhitespace(json, ref index);
            if (index < json.Length)
            {
                throw new FormatException("Unexpected trailing characters at index " + index);
            }
            return value;
        }

        private static object ParseValue(string json, ref int index)
        {
            SkipWhitespace(json, ref index);
            if (index >= json.Length)
            {
                throw new FormatException("Unexpected end of JSON input");
            }

            char c = json[index];
            if (c == '{') return ParseObject(json, ref index);
            if (c == '[') return ParseArray(json, ref index);
            if (c == '"') return ParseString(json, ref index);
            if (c == 't') return ParseLiteral(json, ref index, "true", true);
            if (c == 'f') return ParseLiteral(json, ref index, "false", false);
            if (c == 'n') return ParseLiteral(json, ref index, "null", null);
            if (c == '-' || char.IsDigit(c)) return ParseNumber(json, ref index);

            throw new FormatException("Unexpected character '" + c + "' at index " + index);
        }

        private static Dictionary<string, object> ParseObject(string json, ref int index)
        {
            var result = new Dictionary<string, object>();
            index++; // consume '{'
            SkipWhitespace(json, ref index);
            if (index < json.Length && json[index] == '}')
            {
                index++;
                return result;
            }

            while (true)
            {
                SkipWhitespace(json, ref index);
                if (index >= json.Length || json[index] != '"')
                {
                    throw new FormatException("Expected object key at index " + index);
                }

                string key = ParseString(json, ref index) as string;
                SkipWhitespace(json, ref index);
                if (index >= json.Length || json[index] != ':')
                {
                    throw new FormatException("Expected ':' at index " + index);
                }
                index++;
                result[key] = ParseValue(json, ref index);
                SkipWhitespace(json, ref index);

                if (index >= json.Length)
                {
                    throw new FormatException("Unterminated JSON object");
                }

                if (json[index] == ',')
                {
                    index++;
                    continue;
                }

                if (json[index] == '}')
                {
                    index++;
                    return result;
                }

                throw new FormatException("Expected ',' or '}' at index " + index);
            }
        }

        private static List<object> ParseArray(string json, ref int index)
        {
            var result = new List<object>();
            index++; // consume '['
            SkipWhitespace(json, ref index);
            if (index < json.Length && json[index] == ']')
            {
                index++;
                return result;
            }

            while (true)
            {
                result.Add(ParseValue(json, ref index));
                SkipWhitespace(json, ref index);
                if (index >= json.Length)
                {
                    throw new FormatException("Unterminated JSON array");
                }

                if (json[index] == ',')
                {
                    index++;
                    continue;
                }

                if (json[index] == ']')
                {
                    index++;
                    return result;
                }

                throw new FormatException("Expected ',' or ']' at index " + index);
            }
        }

        private static string ParseString(string json, ref int index)
        {
            var sb = new StringBuilder();
            index++; // consume opening quote
            while (index < json.Length)
            {
                char c = json[index++];
                if (c == '"')
                {
                    return sb.ToString();
                }

                if (c == '\\')
                {
                    if (index >= json.Length)
                    {
                        throw new FormatException("Unterminated escape sequence");
                    }

                    char esc = json[index++];
                    switch (esc)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case '/': sb.Append('/'); break;
                        case 'b': sb.Append('\b'); break;
                        case 'f': sb.Append('\f'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                            if (index + 4 > json.Length)
                            {
                                throw new FormatException("Invalid unicode escape");
                            }
                            sb.Append((char)Convert.ToInt32(json.Substring(index, 4), 16));
                            index += 4;
                            break;
                        default:
                            throw new FormatException("Invalid escape '\\" + esc + "'");
                    }
                }
                else
                {
                    sb.Append(c);
                }
            }

            throw new FormatException("Unterminated JSON string");
        }

        private static object ParseNumber(string json, ref int index)
        {
            int start = index;
            if (json[index] == '-') index++;
            while (index < json.Length && char.IsDigit(json[index])) index++;
            if (index < json.Length && json[index] == '.')
            {
                index++;
                while (index < json.Length && char.IsDigit(json[index])) index++;
            }
            if (index < json.Length && (json[index] == 'e' || json[index] == 'E'))
            {
                index++;
                if (index < json.Length && (json[index] == '+' || json[index] == '-')) index++;
                while (index < json.Length && char.IsDigit(json[index])) index++;
            }

            string token = json.Substring(start, index - start);
            double value;
            if (!double.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out value))
            {
                throw new FormatException("Invalid number '" + token + "'");
            }
            return value;
        }

        private static object ParseLiteral(string json, ref int index, string literal, object value)
        {
            if (string.CompareOrdinal(json, index, literal, 0, literal.Length) != 0)
            {
                throw new FormatException("Invalid literal at index " + index);
            }
            index += literal.Length;
            return value;
        }

        private static void SkipWhitespace(string json, ref int index)
        {
            while (index < json.Length)
            {
                char c = json[index];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
                {
                    index++;
                }
                else
                {
                    break;
                }
            }
        }
    }
}
