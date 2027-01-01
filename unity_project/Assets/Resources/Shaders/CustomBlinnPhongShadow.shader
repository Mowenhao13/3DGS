// CG3DGS self-implemented textbook Blinn-Phong lighting for virtual 3D objects
// (Built-in Render Pipeline, Direct3D12 / Metal).
//
// ForwardBase: Ambient + Lambertian max(0, N.L) + Blinn half-vector specular
//              max(0, N.H)^shininess + real-time shadow map attenuation.
// ForwardAdd:  additive per-pixel point/spot light contributions with attenuation.
// ShadowCaster: renders the object into the shadow map so it casts real-time shadows
//               onto both native meshes and the transparent shadow catcher proxy.
//
// This is deliberately NOT a black-box Standard material: every lighting term is
// written out explicitly in HLSL below.

Shader "CG3DGS/CustomBlinnPhongShadow"
{
    Properties
    {
        _MainTex ("Albedo Texture", 2D) = "white" {}
        _Color ("Albedo Tint", Color) = (0.75, 0.75, 0.78, 1)
        _SpecularColor ("Specular Color", Color) = (1, 1, 1, 1)
        _Shininess ("Shininess", Range(2, 256)) = 48
        _AmbientFactor ("Ambient Factor", Range(0, 1)) = 0.35
        _SpecularStrength ("Specular Strength", Range(0, 4)) = 1.0
        _RimPower ("Rim Power", Range(0.5, 8)) = 3.0
        _RimStrength ("Rim Strength", Range(0, 1)) = 0.0
    }

    SubShader
    {
        Tags { "Queue" = "Geometry" "RenderType" = "Opaque" }

        // ------------------------------------------------------------------
        // ForwardBase: one directional light + ambient + shadow map attenuation.
        // ------------------------------------------------------------------
        Pass
        {
            Name "FORWARD"
            Tags { "LightMode" = "ForwardBase" }

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_fwdbase
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityShadowLibrary.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            float4 _Color;
            float4 _SpecularColor;
            float _Shininess;
            float _AmbientFactor;
            float _SpecularStrength;
            float _RimPower;
            float _RimStrength;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float3 worldPos : TEXCOORD2;
                SHADOW_COORDS(3)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                TRANSFER_SHADOW(o);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 albedo = tex2D(_MainTex, i.uv).rgb * _Color.rgb;
                float3 N = normalize(i.worldNormal);
                float3 worldPos = i.worldPos;
                float3 viewDir = normalize(_WorldSpaceCameraPos - worldPos);

                // Ambient term (scene ambient modulated by the material ambient factor).
                float3 ambient = max(ShadeSH9(half4(N, 1.0)), 0.15) * _AmbientFactor * albedo;

                // Main directional light: Lambertian diffuse + Blinn-Phong specular.
                float3 lightColor = _LightColor0.rgb;
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);
                float ndotl = max(0.0, dot(N, lightDir));
                float3 diffuse = lightColor * albedo * ndotl;

                float3 halfDir = normalize(lightDir + viewDir);
                float ndoth = max(0.0, dot(N, halfDir));
                float3 specular = lightColor * _SpecularColor.rgb
                                  * pow(ndoth, _Shininess) * _SpecularStrength;

                // Rim highlight helps virtual props read against the photorealistic splats.
                float rim = pow(1.0 - saturate(dot(N, viewDir)), _RimPower) * _RimStrength;
                float3 rimTerm = lightColor * _SpecularColor.rgb * rim;

                // Real-time shadow map attenuation for the main light.
                float shadowAttenuation = SHADOW_ATTENUATION(i);
                diffuse *= shadowAttenuation;
                specular *= shadowAttenuation;
                rimTerm *= shadowAttenuation;

                float3 finalColor = ambient + diffuse + specular + rimTerm;
                return fixed4(finalColor, 1.0);
            }
            ENDCG
        }

        // ------------------------------------------------------------------
        // ForwardAdd: additive per-pixel point/spot lights with distance attenuation.
        // ------------------------------------------------------------------
        Pass
        {
            Name "FORWARD_ADD"
            Tags { "LightMode" = "ForwardAdd" }

            Blend One One
            ZWrite Off
            Cull Back

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_fwdadd_fullshadows
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityShadowLibrary.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            float4 _Color;
            float4 _SpecularColor;
            float _Shininess;
            float _AmbientFactor;
            float _SpecularStrength;
            float _RimPower;
            float _RimStrength;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD0;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float3 worldPos : TEXCOORD2;
                SHADOW_COORDS(3)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                TRANSFER_SHADOW(o);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 albedo = tex2D(_MainTex, i.uv).rgb * _Color.rgb;
                float3 N = normalize(i.worldNormal);
                float3 viewDir = normalize(_WorldSpaceCameraPos - i.worldPos);

                float3 lightColor = _LightColor0.rgb;
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz - i.worldPos * _WorldSpaceLightPos0.w);

                UNITY_LIGHT_ATTENUATION(attenuation, i, i.worldPos);

                float ndotl = max(0.0, dot(N, lightDir));
                float3 diffuse = lightColor * albedo * ndotl * attenuation;

                float3 halfDir = normalize(lightDir + viewDir);
                float ndoth = max(0.0, dot(N, halfDir));
                float3 specular = lightColor * _SpecularColor.rgb
                                  * pow(ndoth, _Shininess) * _SpecularStrength * attenuation;

                return fixed4(diffuse + specular, 1.0);
            }
            ENDCG
        }

        // ------------------------------------------------------------------
        // ShadowCaster: explicit depth-only shadow map render for this object.
        // ------------------------------------------------------------------
        Pass
        {
            Name "SHADOWCASTER"
            Tags { "LightMode" = "ShadowCaster" }

            ZWrite On
            ZTest LEqual
            Cull Off

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.5
            #pragma multi_compile_shadowcaster
            #include "UnityCG.cginc"

            struct v2f
            {
                V2F_SHADOW_CASTER;
            };

            v2f vert(appdata_base v)
            {
                v2f o;
                TRANSFER_SHADOW_CASTER_NORMALOFFSET(o);
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                SHADOW_CASTER_FRAGMENT(i);
            }
            ENDCG
        }
    }

    Fallback "VertexLit"
}
