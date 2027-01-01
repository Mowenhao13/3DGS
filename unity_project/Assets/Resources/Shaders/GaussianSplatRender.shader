// CG3DGS Gaussian splat renderer (Built-in Render Pipeline, Direct3D12 / Metal).
//
// Draws sorted splats via CommandBuffer.DrawProcedural: 6 vertices per visible splat forming one
// screen-aligned quad sheared along the 2D covariance eigen axes. The vertex shader reads
// the sorted projection buffer, reconstructs the quad in view space along the camera
// right/up axes and projects through unity_MatrixVP, so Direct3D12 and Metal render-target
// Y conventions stay inside Unity's own projection math. The fragment shader evaluates the
// 2D Gaussian falloff exp(-0.5 d^T Sigma^-1 d) with the EWA conic, discards alpha < 1/255,
// and the depth prepass writes SV_Depth for high-opacity cores so virtual meshes and 3DGS
// occlude each other correctly.
//
// _DebugMode:
//   0 NormalSH          : photorealistic SH splatting with alpha blending (F1)
//   1 EllipsoidGeometry : 3D principal-axis covariance contour rings (F2)
//   2 DepthOrderHeatmap : sorted depth rank + overdraw heatmap (F3)
//   3 DiffuseVsFullSH   : split-screen SH0 diffuse vs full view-dependent SH (F4)
//   4 ColliderOverlay   : semi-transparent splats for proxy wireframe inspection (F5)
//   5 NprStylizedToon   : quantized cel shading with rim contour (F6)

Shader "CG3DGS/GaussianSplatRender"
{
    Properties
    {
        _DebugMode ("Debug Mode (0 NormalSH, 1 Ellipsoid, 2 DepthHeatmap, 3 DiffuseVsFullSH, 4 ColliderOverlay, 5 NprToon)", Int) = 0
        _Color ("Dynamic Light Tint", Color) = (1, 1, 1, 1)
        _GlobalScale ("Global Scale Multiplier", Float) = 1.0
        _SplatOpacityScale ("Splat Opacity Scale", Float) = 1.0
        _DepthWriteThreshold ("Depth Write Alpha Threshold", Float) = 0.45
        _EnableDepthWrite ("Enable Depth Prepass", Float) = 1.0
    }

    CGINCLUDE
    #include "UnityCG.cginc"

    struct SplatProj
    {
        float4 colorDC;     // rgb = SH degree 0 color after dynamic light tint, a = opacity
        float4 colorSH;     // rgb = SH degree 1 view-dependent color after tint, a = opacity
        float4 conicDepth;  // xyz = inverse 2D covariance (Y-up pixels), w = view-space depth
        float4 worldPos;    // xyz = world-space center, w = global scale used for this splat
        float4 axes;        // xy = major eigen axis (Y-up pixels), zw = minor eigen axis (pixels)
        uint4 indexRank;    // x = source splat index, y = visible slot, z = ordinal, w = pad
    };

    StructuredBuffer<SplatProj> _VisibleSplats;
    StructuredBuffer<uint> _SortIndices;
    StructuredBuffer<float> _SortKeys;

    uint _VisibleCount;
    uint _TotalSplatCount;

    int _DebugMode;
    float4 _Color;
    float _GlobalScale;
    float _SplatOpacityScale;
    float _DepthWriteThreshold;
    float _EnableDepthWrite;

    struct appdata
    {
        uint vertexID : SV_VertexID;
    };

    struct v2f
    {
        float4 pos : SV_POSITION;
        float2 quadUV : TEXCOORD0;    // corner offset in the eigen basis, -1..1
        float3 conic : TEXCOORD1;
        float4 colorDC : TEXCOORD2;
        float4 colorSH : TEXCOORD3;
        float4 axes : TEXCOORD4;
        float opacity : TEXCOORD5;
        nointerpolation uint splatIndex : TEXCOORD6;
        nointerpolation uint sortRank : TEXCOORD7;
    };

    v2f vert(appdata v)
    {
        v2f o;
        uint quadIndex = v.vertexID / 6;
        uint corner = v.vertexID % 6;

        // Two triangles covering the eigen-axis-aligned quad.
        float2 cornerOffsets[6];
        cornerOffsets[0] = float2(-1.0, -1.0);
        cornerOffsets[1] = float2( 1.0, -1.0);
        cornerOffsets[2] = float2( 1.0,  1.0);
        cornerOffsets[3] = float2( 1.0,  1.0);
        cornerOffsets[4] = float2(-1.0, -1.0);
        cornerOffsets[5] = float2(-1.0,  1.0);

        uint slot = 0xFFFFFFFFu;
        if (quadIndex < _VisibleCount)
        {
            uint candidate = _SortIndices[quadIndex];
            // Padded sort slots carry the -1e30 sentinel key; skip them entirely.
            if (_SortKeys[quadIndex] > -1e20)
            {
                slot = candidate;
            }
        }

        float2 axis1 = float2(1.0, 0.0);
        float2 axis2 = float2(0.0, 1.0);
        float4 center = float4(0.0, 0.0, 0.0, 1.0);
        float3 conic = float3(1.0, 0.0, 1.0);
        float4 colorDC = float4(0.0, 0.0, 0.0, 0.0);
        float4 colorSH = float4(0.0, 0.0, 0.0, 0.0);
        float opacity = 0.0;
        uint splatIndex = 0u;

        if (slot != 0xFFFFFFFFu)
        {
            SplatProj proj = _VisibleSplats[slot];
            axis1 = proj.axes.xy;
            axis2 = proj.axes.zw;
            center = proj.worldPos;
            conic = proj.conicDepth.xyz;
            colorDC = proj.colorDC;
            colorSH = proj.colorSH;
            opacity = proj.colorDC.a;
            splatIndex = proj.indexRank.x;
        }

        float2 offset = cornerOffsets[corner];
        float2 screenOffset = offset.x * axis1 + offset.y * axis2;

        // Convert the Y-up pixel offset into a world-space offset using the camera axes and
        // the perspective pixel-to-world ratio at the splat depth.
        float3 worldCenter = center.xyz;
        float depth = -mul(UNITY_MATRIX_V, float4(worldCenter, 1.0)).z;
        depth = max(depth, 0.05);
        float p00 = max(unity_CameraProjection._m00, 1e-6);
        float p11 = max(abs(unity_CameraProjection._m11), 1e-6);
        float2 worldPerPixel = 2.0 * depth / (float2(_ScreenParams.x, _ScreenParams.y) * float2(p00, p11));

        float3 camRight = unity_CameraToWorld._m00_m10_m20;
        float3 camUp = unity_CameraToWorld._m01_m11_m21;
        float3 worldOffset = camRight * (screenOffset.x * worldPerPixel.x)
                           + camUp * (screenOffset.y * worldPerPixel.y);

        o.pos = mul(unity_MatrixVP, float4(worldCenter + worldOffset, 1.0));
        o.quadUV = offset;
        o.conic = conic;
        o.colorDC = colorDC;
        o.colorSH = colorSH;
        o.axes = float4(axis1, axis2);
        o.opacity = opacity;
        o.splatIndex = splatIndex;
        o.sortRank = quadIndex;
        return o;
    }

    // Gaussian falloff in the conic metric. d is the pixel offset from the splat center.
    float SplatAlpha(v2f i)
    {
        float2 d = i.quadUV.x * i.axes.xy + i.quadUV.y * i.axes.zw;
        float mahal = d.x * d.x * i.conic.x + 2.0 * d.x * d.y * i.conic.y + d.y * d.y * i.conic.z;
        float alpha = exp(-0.5 * mahal) * i.opacity * _SplatOpacityScale;
        return saturate(alpha);
    }

    float4 ShadeDebug(v2f i, float alpha)
    {
        float4 color = i.colorSH;

        if (_DebugMode == 3)
        {
            // Split-screen SH degree 0 diffuse (left) vs full SH (right).
            float2 screenUV = i.pos.xy / _ScreenParams.xy;
            color = screenUV.x < 0.5 ? i.colorDC : i.colorSH;
            if (abs(i.pos.x - _ScreenParams.x * 0.5) < 1.5) color.rgb = 1.0;
        }
        else if (_DebugMode == 5)
        {
            // NPR toon: 3-band luminance quantization plus a rim contour.
            float lum = dot(i.colorSH.rgb, float3(0.299, 0.587, 0.114));
            float band = floor(saturate(lum) * 3.0) / 3.0 + 0.12;
            color.rgb = i.colorSH.rgb * band / max(lum, 1e-4);
            float rim = smoothstep(0.55, 1.0, length(i.quadUV));
            color.rgb = lerp(color.rgb, float3(0.05, 0.05, 0.08), rim * 0.7);
        }
        else if (_DebugMode == 1)
        {
            // Principal-axis covariance contour rings.
            float r = length(i.quadUV);
            float ring = 1.0 - saturate(abs(frac(r * 2.0) - 0.5) * 2.0);
            color.rgb = lerp(float3(0.10, 0.85, 1.00), float3(1.00, 0.45, 0.10), r);
            color.rgb += ring * 0.30;
        }
        else if (_DebugMode == 2)
        {
            // Sorted depth rank heatmap.
            float rankT = (float)i.sortRank / max((float)_VisibleCount, 1.0);
            color.rgb = lerp(float3(0.10, 0.20, 1.00), float3(1.00, 0.15, 0.05), saturate(rankT));
        }
        else if (_DebugMode == 4)
        {
            // Semi-transparent splats for proxy collider wireframe inspection.
            color.rgb *= 0.78;
        }

        return color;
    }
    ENDCG

    SubShader
    {
        Tags { "Queue" = "Transparent" "RenderType" = "Transparent" "IgnoreProjector" = "True" }

        // ------------------------------------------------------------------
        // Pass 0: depth prepass. Writes SV_Depth only for high-opacity splat
        // cores so native meshes and physics props occlude and are occluded.
        // ------------------------------------------------------------------
        Pass
        {
            Name "DEPTH_PREPASS"
            Tags { "LightMode" = "Always" }
            ZWrite On
            ZTest LEqual
            Cull Off
            ColorMask 0
            Blend Off

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment fragDepth
            #pragma target 4.5
            #pragma multi_compile_instancing

            struct fragOut
            {
                float4 color : SV_Target;
                float depth : SV_Depth;
            };

            fragOut fragDepth(v2f i)
            {
                fragOut o;
                float alpha = SplatAlpha(i);
                clip(alpha - max(_DepthWriteThreshold, 1.0 / 255.0));

                // SV_Position.z already holds the interpolated device depth of the quad
                // plane, which stays correct under reversed-Z on Direct3D12 and Metal.
                o.depth = i.pos.z;
                o.color = float4(0.0, 0.0, 0.0, 0.0);
                return o;
            }
            ENDCG
        }

        // ------------------------------------------------------------------
        // Pass 1: premultiplied alpha-blended color pass (back-to-front).
        // ------------------------------------------------------------------
        Pass
        {
            Name "FORWARD"
            Tags { "LightMode" = "Always" }
            ZWrite Off
            ZTest LEqual
            Cull Off
            Blend One OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment fragColor
            #pragma target 4.5
            #pragma multi_compile_instancing

            float4 fragColor(v2f i) : SV_Target
            {
                float alpha = SplatAlpha(i);
                clip(alpha - (1.0 / 255.0));

                float4 color = ShadeDebug(i, alpha);
                if (_DebugMode == 4)
                {
                    alpha *= 0.78;
                }

                #ifndef UNITY_COLORSPACE_GAMMA
                // Trained PLY coefficients reconstruct display RGB.
                if (_DebugMode == 0 || _DebugMode == 3 || _DebugMode == 4)
                    color.rgb = GammaToLinearSpace(saturate(color.rgb));
                #endif
                color.a = saturate(alpha);
                color.rgb *= color.a;
                return color;
            }
            ENDCG
        }

        Pass
        {
            Name "COLLIDER_LINES"
            ZWrite Off
            ZTest LEqual
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha
            CGPROGRAM
            #pragma target 4.5
            #pragma vertex vertLines
            #pragma fragment fragLines
            float4 vertLines(float4 vertex : POSITION) : SV_POSITION
            {
                vertex.y += 0.035; // Lift outlines just above the reconstructed floor.
                return UnityObjectToClipPos(vertex);
            }
            float4 fragLines() : SV_Target { return float4(0.05, 0.88, 0.94, 0.82); }
            ENDCG
        }
    }

    Fallback Off
}
