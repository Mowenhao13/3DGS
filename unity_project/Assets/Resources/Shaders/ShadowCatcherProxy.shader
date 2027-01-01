// CG3DGS transparent shadow catcher for the proxy_collider.obj mesh
// (Built-in Render Pipeline, Direct3D12 / Metal).
//
// The proxy is completely transparent where unshadowed and smoothly darkens the
// underlying 3DGS pixels inside cast shadows via LIGHT_ATTENUATION, so virtual objects
// and dynamic lights appear to cast crisp contact shadows onto the reconstructed scene.
// Analytic shadows cover transparent receivers without a depth sample.

Shader "CG3DGS/ShadowCatcherProxy"
{
    Properties
    {
        _ShadowSphere ("Optional Sphere Center and Radius", Vector) = (0, 0, 0, 0)
        _ShadowSphere2 ("Second Sphere", Vector) = (0, 0, 0, 0)
        _ShadowSphere3 ("Third Sphere", Vector) = (0, 0, 0, 0)
        _ShadowStrength ("Shadow Strength", Range(0, 1)) = 0.75
        _ShadowSoftness ("Shadow Softness", Range(0.001, 0.5)) = 0.08
        _BaseDarkening ("Unshadowed Darkening", Range(0, 1)) = 0.0
        _PointPoolStrength ("Point Light Pool Strength", Range(0, 2)) = 0.16
        _PointPoolRange ("Point Light Pool Range", Float) = 6.0
        _Tint ("Tint", Color) = (1, 1, 1, 1)
    }

    SubShader
    {
        Tags { "Queue" = "Transparent" "RenderType" = "Transparent" "IgnoreProjector" = "True" }

        // ------------------------------------------------------------------
        // Pass 0: transparent shadow darkening over the 3DGS pixels.
        // ------------------------------------------------------------------
        Pass
        {
            Name "SHADOW_CATCHER"
            Tags { "LightMode" = "ForwardBase" }

            ZWrite Off
            ZTest LEqual
            Cull Off
            Blend DstColor Zero

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_fwdbase
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityShadowLibrary.cginc"

            float4 _ShadowSphere, _ShadowSphere2, _ShadowSphere3;
            float _ShadowStrength;
            float _ShadowSoftness;
            float _BaseDarkening;
            float _PointPoolStrength;
            float _PointPoolRange;
            float4 _Tint;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float3 worldNormal : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                SHADOW_COORDS(2)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                TRANSFER_SHADOW(o);
                return o;
            }

            float SphereShadow(float3 position, float3 sunDir, float4 sphere)
            {
                if (sphere.w <= 0.0) return 0.0;
                float3 delta = sphere.xyz - position;
                float t = dot(delta, sunDir);
                if (t <= 0.0) return 0.0;
                float d = length(delta - t * sunDir);
                float edge = max(_ShadowSoftness * t, 0.012);
                float coverage = 1.0 - smoothstep(sphere.w - edge, sphere.w + edge, d);
                float contact = 1.0 - smoothstep(0.95, 1.55, length(delta) / sphere.w);
                return max(coverage, contact);
            }

            fixed4 frag(v2f i) : SV_Target
            {
                // Real-time shadow map attenuation for the main directional light.
                float shadowAttenuation = SHADOW_ATTENUATION(i);
                float shadow = 1.0 - shadowAttenuation;
                shadow = smoothstep(_ShadowSoftness, 1.0 - _ShadowSoftness, shadow);

                // Combine coverage before multiplying the background once.
                float3 sunDir = normalize(_WorldSpaceLightPos0.xyz);
                shadow = max(shadow, SphereShadow(i.worldPos, sunDir, _ShadowSphere));
                shadow = max(shadow, SphereShadow(i.worldPos, sunDir, _ShadowSphere2));
                shadow = max(shadow, SphereShadow(i.worldPos, sunDir, _ShadowSphere3));

                float darkening = lerp(1.0, 1.0 - _ShadowStrength, shadow);
                darkening *= lerp(1.0, 0.85, _BaseDarkening);
                float3 multiplier = lerp(float3(darkening, darkening, darkening), _Tint.rgb, 0.15);

                // Blend DstColor Zero: multiply the underlying 3DGS pixels by the factor.
                fixed4 result = fixed4(multiplier, 1.0);
                return result;
            }
            ENDCG
        }

        // ------------------------------------------------------------------
        // Pass 1: additive point-light pool illumination on the ground.
        // ------------------------------------------------------------------
        Pass
        {
            Name "POINT_POOL"
            Tags { "LightMode" = "ForwardAdd" }

            ZWrite Off
            ZTest LEqual
            Cull Off
            Blend One One

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_fwdadd_fullshadows
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityShadowLibrary.cginc"

            float _PointPoolStrength;
            float _PointPoolRange;
            float4 _Tint;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float3 worldNormal : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                SHADOW_COORDS(2)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                TRANSFER_SHADOW(o);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 N = normalize(i.worldNormal);
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz - i.worldPos * _WorldSpaceLightPos0.w);
                float ndotl = max(0.0, dot(N, lightDir));

                // ForwardAdd gives _WorldSpaceLightPos0 in world space for point/spot lights.
                float3 toLight = _WorldSpaceLightPos0.xyz - i.worldPos;
                float dist = length(toLight);
                float atten = 0.0;
                if (_WorldSpaceLightPos0.w > 0.5)
                {
                    atten = saturate(1.0 - dist / max(_PointPoolRange, 0.001));
                    atten *= atten;
                }

                float3 pool = min(_LightColor0.rgb * ndotl * atten * _PointPoolStrength, 0.14);
                return fixed4(pool * _Tint.rgb, 1.0);
            }
            ENDCG
        }
    }

    Fallback Off
}
