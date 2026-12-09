/**
 * LAST TRIBE × KRYSTAL STACK // BABYLON.JS SLIM BROWSER CLIENT, CMS & WSL BRIDGE
 * ==============================================================================
 * Runs the slimmed-down browser client connected to the WSL Linux / Vulkan Power Profile
 * backend while preserving `dusan-game` ConnectionEngine offline sandbox failover and
 * supporting both the live `/sk/demo` 2x3 6-zone tabletop modes (`Tlačený`..`3D`) and
 * the 5 Krystal procedural modes, bounded by pre-render parabola y(z) = 148 - 0.0382*z^2.
 */

export const VITAL_MAX_HP = 6;
export const UMA_SATURATION_THRESHOLD = 0.78;
export const OPTIMAL_PRERENDER_PARABOLA = Object.freeze({
  parabolaId: "PARABOLA_B_GOLDEN_PRERENDER",
  hVertex: 148.0,
  alpha: 0.0382,
  evaluateY(z) {
    return this.hVertex - this.alpha * (z * z);
  },
});

export function detectSlimBrowserRenderMode(capabilities = { webgpu: false, webgl2: true }, umaObserved = 0.34) {
  if (umaObserved >= UMA_SATURATION_THRESHOLD) {
    return { mode: "STATE_B_INLINE_SVG_ZERO_WEBGL", serverOffload: "WSL_CPU_AVX512_FALLBACK", vitalMaxHp: VITAL_MAX_HP };
  }
  if (capabilities.webgpu) {
    return { mode: "BABYLON_WEBGPU_THIN_HEX_AND_6ZONE", serverOffload: "WSL_VULKAN_POWER_PROFILE", vitalMaxHp: VITAL_MAX_HP };
  }
  if (capabilities.webgl2) {
    return { mode: "BABYLON_OPENGL_WEBGL2_SLIM_TABLETOP", serverOffload: "WSL_OPENCL_AND_ZINK_BRIDGE", vitalMaxHp: VITAL_MAX_HP };
  }
  return { mode: "STATE_B_INLINE_SVG_ZERO_WEBGL", serverOffload: "WSL_HEADLESS_STREAM", vitalMaxHp: VITAL_MAX_HP };
}
