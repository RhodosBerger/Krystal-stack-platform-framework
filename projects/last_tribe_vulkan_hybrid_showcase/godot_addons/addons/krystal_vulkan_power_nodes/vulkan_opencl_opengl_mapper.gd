@tool
extends EditorPlugin
class_name KrystalVulkanOpenClOpenGlMapper
# Maps Godot 4 nodes onto Vulkan Power Profile (primary), OpenCL (clvk DMA-BUF), and OpenGL (Zink).

const VITAL_MAX_HP: int = 6
const UMA_LIMIT: float = 0.78
const PRERENDER_ALPHA: float = 0.0382
const PRERENDER_H0: float = 148.0

func sample_prerender_parabola(z_depth: float) -> float:
	return PRERENDER_H0 - PRERENDER_ALPHA * (z_depth * z_depth)

func map_node_to_synthesized_api(node_name: String, preferred_api: String = "VULKAN_POWER_PROFILE", uma_now: float = 0.34) -> Dictionary:
	if uma_now >= UMA_LIMIT:
		return {"accepted": false, "fallback": "STATE_B_FLAT_SVG_ZERO_WEBGL", "delta_s": 0, "vital_max_hp": VITAL_MAX_HP}
	return {
		"accepted": true,
		"node": node_name,
		"api": preferred_api,
		"frame_bytes": 128,
		"vital_max_hp": VITAL_MAX_HP
	}
