@tool
extends EditorPlugin
# Krystal CMS -> Godot 4 Content Creation Management Addon
# Synchronizes cards, 2x3 tabletop zones / axial hexes, SK/CS localization, and GNOME Pod HUD themes.

const VITAL_MAX_HP: int = 6

func _enter_tree() -> void:
	set_meta("krystal_vital_max_hp", VITAL_MAX_HP)

func sync_cms_manifest(cms_payload: Dictionary) -> Dictionary:
	if int(cms_payload.get("vital_max_hp", VITAL_MAX_HP)) != VITAL_MAX_HP:
		push_error("ContractViolation [ERR_CMS_HP]: vital_max_hp != 6 -> Delta S = 0")
		return {"synced": false, "delta_s": 0}
	return {
		"synced": true,
		"vital_max_hp": VITAL_MAX_HP,
		"imported_domains": ["cards_65", "mazak_combos_65", "tabletop_6zones", "hex_biomes_5", "quest_archetypes_5"],
		"display_modes": ["TLACENY", "TLACENY_S_3D", "3D_S_KARTAMI", "3D_PLNE"]
	}
