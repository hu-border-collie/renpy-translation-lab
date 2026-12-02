"""Semantic design tokens for light and dark Fluent 2 GUI themes.

Centralises every colour value that differs between the light and dark
stylesheets.  ``theme_helpers.load_theme_stylesheet`` reads the template QSS
and substitutes these tokens via ``string.Template``.

Token naming convention
-----------------------
* ``bg_*``   – background colours
* ``fg_*``   – foreground / text colours
* ``border_*`` – border colours
* ``accent_*`` – accent / brand colours
* ``nav_*``    – navigation indicator colours
* ``focus_*``  – keyboard focus stroke colours
* ``badge_*`` – status badge colours
* ``gradient_*`` – semantic fill colours (solid modern tokens)
* ``log_*``      – log syntax highlighter colours
* ``diff_*``     – unified diff highlighter colours
* ``timeline_*`` – wizard step timeline colours
* ``toast_*``    – floating toast notification colours
* ``scrollbar_*`` – scrollbar colours
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Light theme tokens (Fluent 2 / Windows default blue)
# ---------------------------------------------------------------------------
LIGHT_TOKENS: dict[str, str] = {
    # -- Global backgrounds ---------------------------------------------------
    "bg_window": "#F3F3F3",
    "bg_surface": "#F9F9F9",
    "bg_surface_alt": "#F3F3F3",       # Sidebar / subtle surface alternation
    "bg_elevated": "#FFFFFF",          # GroupBox / cards
    "bg_input": "#FBFBFB",
    "bg_input_focus": "#FFFFFF",
    "bg_disabled": "#F5F5F5",
    "bg_subtle_hover": "#F0F0F0",
    "bg_subtle_pressed": "#EBEBEB",

    # -- Card surfaces (flat, solid border) -----------------------------------
    "bg_card": "#FFFFFF",
    "border_card": "#E5E5E5",
    "border_card_top": "#E5E5E5",

    # -- Foreground / text -----------------------------------------------------
    "fg_primary": "#1A1A1A",
    "fg_secondary": "#5D5D5D",
    "fg_muted": "#6B6B6B",
    "fg_hint": "#5D5D5D",
    "fg_body": "#1A1A1A",
    "fg_mono": "#1A1A1A",
    "fg_disabled": "#6B6B6B",
    "fg_disabled_strong": "#5D5D5D",
    "fg_on_accent": "#FFFFFF",
    "fg_on_semantic": "#FFFFFF",

    # -- Borders ---------------------------------------------------------------
    "border_default": "#E5E5E5",
    "border_light": "#EBEBEB",
    "border_hover": "#CCCCCC",
    "border_control_bottom": "#CCCCCC",
    "border_input_bottom": "#868686",
    "focus_stroke_outer": "#1A1A1A",

    # -- Accent (Windows default blue) -----------------------------------------
    "accent_primary": "#005FB8",
    "accent_primary_hover": "#196EBE",
    "accent_header": "#003E92",
    "nav_indicator": "#005FB8",

    # -- Tab styling -----------------------------------------------------------
    "tab_fg": "#6B6B6B",
    "tab_fg_selected": "#005FB8",
    "tab_border_selected": "#005FB8",
    "tab_fg_hover": "#1A1A1A",
    "tab_border_hover": "#CCCCCC",

    # -- Splitter --------------------------------------------------------------
    "splitter_handle": "#E5E5E5",
    "splitter_handle_hover": "#CCCCCC",

    # -- API key dialog --------------------------------------------------------
    "bg_dialog": "#F9F9F9",
    "fg_dialog": "#1A1A1A",
    "fg_dialog_label": "#1A1A1A",
    "bg_api_status": "#F3F3F3",
    "border_api_status": "#E5E5E5",
    "fg_api_status": "#1A1A1A",
    "bg_api_input": "#FBFBFB",
    "border_api_input": "#E5E5E5",
    "fg_api_input": "#1A1A1A",
    "border_api_input_focus": "#005FB8",
    "bg_api_input_focus": "#FFFFFF",
    "bg_api_list": "#FFFFFF",
    "border_api_list": "#E5E5E5",
    "fg_api_list": "#1A1A1A",
    "bg_api_list_selected": "#E5F0FA",
    "fg_api_list_selected": "#003E92",

    # -- Primary action buttons (solid semantic fill) --------------------------
    "gradient_primary_start": "#005FB8",
    "gradient_primary_end": "#005FB8",
    "gradient_primary_hover_start": "#196EBE",
    "gradient_primary_hover_end": "#196EBE",
    "gradient_primary_pressed_start": "#286EB3",
    "gradient_primary_pressed_end": "#286EB3",

    # -- Default buttons -------------------------------------------------------
    "bg_button": "#FBFBFB",
    "border_button": "#E5E5E5",
    "fg_button": "#1A1A1A",
    "bg_button_hover": "#F5F5F5",
    "border_button_hover": "#CCCCCC",
    "fg_button_hover": "#1A1A1A",
    "bg_button_pressed": "#EFEFEF",
    "bg_button_disabled": "#F5F5F5",
    "border_button_disabled": "#E5E5E5",
    "fg_button_disabled": "#6B6B6B",

    # -- Secondary buttons (mirror of defaults but explicit) -------------------
    "bg_secondary": "#FBFBFB",
    "border_secondary": "#E5E5E5",
    "fg_secondary_btn": "#1A1A1A",
    "bg_secondary_hover": "#F5F5F5",
    "border_secondary_hover": "#CCCCCC",
    "fg_secondary_hover": "#1A1A1A",
    "bg_secondary_pressed": "#EFEFEF",
    "bg_secondary_disabled": "#F5F5F5",
    "border_secondary_disabled": "#E5E5E5",
    "fg_secondary_disabled": "#6B6B6B",

    # -- Split select button ---------------------------------------------------
    "fg_split_select": "#005FB8",
    "bg_split_select_hover": "#F0F0F0",
    "border_split_select_hover": "#E5E5E5",
    "fg_split_select_hover": "#003E92",
    "bg_split_select_pressed": "#EBEBEB",
    "fg_split_select_disabled": "#6B6B6B",

    # -- Danger button (kill) --------------------------------------------------
    "gradient_danger_start": "#C42B1C",
    "gradient_danger_end": "#C42B1C",
    "gradient_danger_hover_start": "#B02518",
    "gradient_danger_hover_end": "#B02518",
    "gradient_danger_pressed_start": "#991F14",
    "gradient_danger_pressed_end": "#991F14",
    "bg_danger_disabled": "#F5F5F5",
    "border_danger_disabled": "#E5E5E5",
    "fg_danger_disabled": "#6B6B6B",

    # -- Success / apply button ------------------------------------------------
    "gradient_success_start": "#0F7B0F",
    "gradient_success_end": "#0F7B0F",
    "gradient_success_hover_start": "#0D6B0D",
    "gradient_success_hover_end": "#0D6B0D",
    "gradient_success_pressed_start": "#0A590A",
    "gradient_success_pressed_end": "#0A590A",
    "bg_success_disabled": "#F5F5F5",
    "border_success_disabled": "#E5E5E5",
    "fg_success_disabled": "#6B6B6B",

    # -- Log view (neutral dark console preserved in light mode) ---------------
    "bg_log": "#1C1C1C",
    "border_log": "#333333",
    "fg_log": "#F3F3F3",

    # -- Status badges (opaque hex) --------------------------------------------
    "badge_neutral_fg": "#5D5D5D",
    "badge_neutral_bg": "#EFEFEF",
    "badge_neutral_border": "#D6D6D6",
    "badge_success_fg": "#0F7B0F",
    "badge_success_bg": "#DFF6DD",
    "badge_success_border": "#9FD89F",
    "badge_info_fg": "#005FB8",
    "badge_info_bg": "#EAF2FA",
    "badge_info_border": "#A8C9EB",
    "badge_warning_fg": "#9D5D00",
    "badge_warning_bg": "#FFF4CE",
    "badge_warning_border": "#E5C97B",
    "badge_danger_fg": "#C42B1C",
    "badge_danger_bg": "#FDE7E9",
    "badge_danger_border": "#E8A8AE",

    # -- Diagnostics -----------------------------------------------------------
    "bg_diag_facts": "#F3F3F3",
    "border_diag_facts": "#E5E5E5",
    "fg_diag_facts": "#1A1A1A",
    "bg_diag_input": "#FBFBFB",
    "border_diag_input": "#E5E5E5",
    "fg_diag_input": "#1A1A1A",

    # -- GroupBox title --------------------------------------------------------
    "bg_groupbox_title": "#FFFFFF",
    "fg_groupbox_title": "#1A1A1A",

    # -- ComboBox dropdown list ------------------------------------------------
    "bg_combo_dropdown": "#FFFFFF",
    "fg_combo_dropdown": "#1A1A1A",
    "bg_combo_dropdown_selected": "#E5F0FA",
    "fg_combo_dropdown_selected": "#003E92",
    "border_combo_dropdown": "#E5E5E5",

    # -- Progress bar ----------------------------------------------------------
    "border_progress": "#E5E5E5",
    "bg_progress": "#F3F3F3",
    "fg_progress": "#1A1A1A",
    "progress_track_bg": "#E0E0E0",
    "gradient_progress_start": "#2B8AE8",
    "gradient_progress_end": "#2B8AE8",

    # -- Table -----------------------------------------------------------------
    "border_table": "#E5E5E5",
    "bg_table": "#FFFFFF",
    "bg_table_alt": "#F9F9F9",
    "fg_table": "#1A1A1A",
    "gridline_table": "#EBEBEB",
    "bg_table_hover": "rgba(0, 0, 0, 0.04)",
    "bg_table_selected": "#E5F0FA",
    "fg_table_selected": "#1A1A1A",
    "bg_table_selected_solid": "#E5F0FA",
    "fg_table_selected_solid": "#003E92",
    "bg_table_header": "#F9F9F9",
    "fg_table_header": "#5D5D5D",
    "border_table_header": "#EBEBEB",

    # -- Findings views --------------------------------------------------------
    "bg_findings": "#FFFFFF",
    "border_findings": "#E5E5E5",
    "fg_findings": "#1A1A1A",

    # -- Section labels --------------------------------------------------------
    "fg_section": "#1A1A1A",
    "fg_workflow_section": "#1A1A1A",

    # -- Separators ------------------------------------------------------------
    "color_separator": "#EBEBEB",
    "color_action_separator": "#EBEBEB",

    # -- Scrollbar -------------------------------------------------------------
    "scrollbar_handle": "rgba(0, 0, 0, 0.22)",
    "scrollbar_handle_hover": "rgba(0, 0, 0, 0.42)",

    # -- Log syntax highlighter (on dark #1C1C1C console) ----------------------
    "log_error": "#F87171",
    "log_warning": "#FBBF24",
    "log_success": "#4ADE80",
    "log_info": "#60CDFF",
    "log_json_key": "#67E8F9",

    # -- Diff highlighter ------------------------------------------------------
    "diff_add_fg": "#0F7B0F",
    "diff_add_bg": "#DFF6DD",
    "diff_del_fg": "#C42B1C",
    "diff_del_bg": "#FDE7E9",
    "diff_hunk_fg": "#005FB8",

    # -- Wizard timeline -------------------------------------------------------
    "timeline_pending_bg": "#EFEFEF",
    "timeline_pending_border": "#CCCCCC",
    "timeline_pending_fg": "#6B6B6B",
    "timeline_active": "#005FB8",
    "timeline_active_fg": "#003E92",
    "timeline_success": "#0F7B0F",
    "timeline_success_fg": "#0F7B0F",
    "timeline_failed": "#C42B1C",
    "timeline_failed_fg": "#C42B1C",
    "timeline_waiting": "#9D5D00",
    "timeline_waiting_fg": "#9D5D00",

    # -- Toast notification ----------------------------------------------------
    "toast_surface_bg": "#FFFFFF",
    "toast_border": "#E5E5E5",
    "toast_fg": "#1A1A1A",
    "toast_shadow": "rgba(0, 0, 0, 0.14)",
    "toast_success_bg": "#0F7B0F",
    "toast_warning_bg": "#9D5D00",
    "toast_error_bg": "#C42B1C",

    # -- Split status active row -----------------------------------------------
    "bg_split_row_current": "#EAEAEA",
    "fg_split_row_current": "#1A1A1A",
}


# ---------------------------------------------------------------------------
# Dark theme tokens (Fluent 2 / Windows default blue)
# ---------------------------------------------------------------------------
DARK_TOKENS: dict[str, str] = {
    # -- Global backgrounds ---------------------------------------------------
    "bg_window": "#202020",
    "bg_surface": "#272727",
    "bg_surface_alt": "#202020",
    "bg_elevated": "#2B2B2B",
    "bg_input": "#2D2D2D",
    "bg_input_focus": "#1F1F1F",
    "bg_disabled": "#2A2A2A",
    "bg_subtle_hover": "#323232",
    "bg_subtle_pressed": "#2A2A2A",

    # -- Card surfaces (flat, solid border) -----------------------------------
    "bg_card": "#2B2B2B",
    "border_card": "#1D1D1D",
    "border_card_top": "#1D1D1D",

    # -- Foreground / text -----------------------------------------------------
    "fg_primary": "#FFFFFF",
    "fg_secondary": "#CFCFCF",
    "fg_muted": "#9E9E9E",
    "fg_hint": "#A6A6A6",
    "fg_body": "#E6E6E6",
    "fg_mono": "#E6E6E6",
    "fg_disabled": "#9A9A9A",
    "fg_disabled_strong": "#B0B0B0",
    "fg_on_accent": "#000000",
    "fg_on_semantic": "#FFFFFF",

    # -- Borders ---------------------------------------------------------------
    "border_default": "#303030",
    "border_light": "#333333",
    "border_hover": "#454545",
    "border_control_bottom": "#3A3A3A",
    "border_input_bottom": "#9A9A9A",
    "focus_stroke_outer": "#FFFFFF",

    # -- Accent (Windows default blue) -----------------------------------------
    "accent_primary": "#60CDFF",
    "accent_primary_hover": "#5ABCE9",
    "accent_header": "#99EBFF",
    "nav_indicator": "#60CDFF",

    # -- Tab styling -----------------------------------------------------------
    "tab_fg": "#9E9E9E",
    "tab_fg_selected": "#60CDFF",
    "tab_border_selected": "#60CDFF",
    "tab_fg_hover": "#FFFFFF",
    "tab_border_hover": "#454545",

    # -- Splitter --------------------------------------------------------------
    "splitter_handle": "#333333",
    "splitter_handle_hover": "#454545",

    # -- API key dialog --------------------------------------------------------
    "bg_dialog": "#272727",
    "fg_dialog": "#FFFFFF",
    "fg_dialog_label": "#E6E6E6",
    "bg_api_status": "#202020",
    "border_api_status": "#333333",
    "fg_api_status": "#E6E6E6",
    "bg_api_input": "#2D2D2D",
    "border_api_input": "#303030",
    "fg_api_input": "#FFFFFF",
    "border_api_input_focus": "#60CDFF",
    "bg_api_input_focus": "#1F1F1F",
    "bg_api_list": "#272727",
    "border_api_list": "#333333",
    "fg_api_list": "#E6E6E6",
    "bg_api_list_selected": "#364B55",
    "fg_api_list_selected": "#FFFFFF",

    # -- Primary action buttons (solid semantic fill) --------------------------
    "gradient_primary_start": "#60CDFF",
    "gradient_primary_end": "#60CDFF",
    "gradient_primary_hover_start": "#5ABCE9",
    "gradient_primary_hover_end": "#5ABCE9",
    "gradient_primary_pressed_start": "#55ACD4",
    "gradient_primary_pressed_end": "#55ACD4",

    # -- Default buttons -------------------------------------------------------
    "bg_button": "#2D2D2D",
    "border_button": "#363636",
    "fg_button": "#FFFFFF",
    "bg_button_hover": "#353535",
    "border_button_hover": "#454545",
    "fg_button_hover": "#FFFFFF",
    "bg_button_pressed": "#272727",
    "bg_button_disabled": "#2A2A2A",
    "border_button_disabled": "#333333",
    "fg_button_disabled": "#9A9A9A",

    # -- Secondary buttons -----------------------------------------------------
    "bg_secondary": "#2D2D2D",
    "border_secondary": "#363636",
    "fg_secondary_btn": "#FFFFFF",
    "bg_secondary_hover": "#353535",
    "border_secondary_hover": "#454545",
    "fg_secondary_hover": "#FFFFFF",
    "bg_secondary_pressed": "#272727",
    "bg_secondary_disabled": "#2A2A2A",
    "border_secondary_disabled": "#333333",
    "fg_secondary_disabled": "#9A9A9A",

    # -- Split select button ---------------------------------------------------
    "fg_split_select": "#60CDFF",
    "bg_split_select_hover": "#323232",
    "border_split_select_hover": "#454545",
    "fg_split_select_hover": "#99EBFF",
    "bg_split_select_pressed": "#2A2A2A",
    "fg_split_select_disabled": "#9A9A9A",

    # -- Danger button (kill) --------------------------------------------------
    "gradient_danger_start": "#C42B1C",
    "gradient_danger_end": "#C42B1C",
    "gradient_danger_hover_start": "#B02518",
    "gradient_danger_hover_end": "#B02518",
    "gradient_danger_pressed_start": "#991F14",
    "gradient_danger_pressed_end": "#991F14",
    "bg_danger_disabled": "#2A2A2A",
    "border_danger_disabled": "#333333",
    "fg_danger_disabled": "#9A9A9A",

    # -- Success / apply button ------------------------------------------------
    "gradient_success_start": "#0F7B0F",
    "gradient_success_end": "#0F7B0F",
    "gradient_success_hover_start": "#0D6B0D",
    "gradient_success_hover_end": "#0D6B0D",
    "gradient_success_pressed_start": "#0A590A",
    "gradient_success_pressed_end": "#0A590A",
    "bg_success_disabled": "#2A2A2A",
    "border_success_disabled": "#333333",
    "fg_success_disabled": "#9A9A9A",

    # -- Log view (neutral dark console) ---------------------------------------
    "bg_log": "#1C1C1C",
    "border_log": "#333333",
    "fg_log": "#F3F3F3",

    # -- Status badges (opaque hex) --------------------------------------------
    "badge_neutral_fg": "#CFCFCF",
    "badge_neutral_bg": "#323232",
    "badge_neutral_border": "#454545",
    "badge_success_fg": "#6CCB5F",
    "badge_success_bg": "#393D1B",
    "badge_success_border": "#4D6B2A",
    "badge_info_fg": "#60CDFF",
    "badge_info_bg": "#213240",
    "badge_info_border": "#335673",
    "badge_warning_fg": "#FCE100",
    "badge_warning_bg": "#433519",
    "badge_warning_border": "#6E5824",
    "badge_danger_fg": "#FF99A4",
    "badge_danger_bg": "#442726",
    "badge_danger_border": "#783B3A",

    # -- Diagnostics -----------------------------------------------------------
    "bg_diag_facts": "#202020",
    "border_diag_facts": "#333333",
    "fg_diag_facts": "#E6E6E6",
    "bg_diag_input": "#2D2D2D",
    "border_diag_input": "#303030",
    "fg_diag_input": "#FFFFFF",

    # -- GroupBox title --------------------------------------------------------
    "bg_groupbox_title": "#2B2B2B",
    "fg_groupbox_title": "#FFFFFF",

    # -- ComboBox dropdown list ------------------------------------------------
    "bg_combo_dropdown": "#2C2C2C",
    "fg_combo_dropdown": "#FFFFFF",
    "bg_combo_dropdown_selected": "#364B55",
    "fg_combo_dropdown_selected": "#FFFFFF",
    "border_combo_dropdown": "#3A3A3A",

    # -- Progress bar ----------------------------------------------------------
    "border_progress": "#3A3A3A",
    "bg_progress": "#202020",
    "fg_progress": "#FFFFFF",
    "progress_track_bg": "#3D3D3D",
    "gradient_progress_start": "#0F6CBD",
    "gradient_progress_end": "#0F6CBD",

    # -- Table -----------------------------------------------------------------
    "border_table": "#333333",
    "bg_table": "#272727",
    "bg_table_alt": "#2B2B2B",
    "fg_table": "#E6E6E6",
    "gridline_table": "#333333",
    "bg_table_hover": "rgba(255, 255, 255, 0.06)",
    "bg_table_selected": "#364B55",
    "fg_table_selected": "#FFFFFF",
    "bg_table_selected_solid": "#364B55",
    "fg_table_selected_solid": "#FFFFFF",
    "bg_table_header": "#272727",
    "fg_table_header": "#CFCFCF",
    "border_table_header": "#333333",

    # -- Findings views --------------------------------------------------------
    "bg_findings": "#272727",
    "border_findings": "#333333",
    "fg_findings": "#E6E6E6",

    # -- Section labels --------------------------------------------------------
    "fg_section": "#FFFFFF",
    "fg_workflow_section": "#FFFFFF",

    # -- Separators ------------------------------------------------------------
    "color_separator": "#333333",
    "color_action_separator": "#333333",

    # -- Scrollbar -------------------------------------------------------------
    "scrollbar_handle": "rgba(255, 255, 255, 0.22)",
    "scrollbar_handle_hover": "rgba(255, 255, 255, 0.42)",

    # -- Log syntax highlighter ------------------------------------------------
    "log_error": "#FF99A4",
    "log_warning": "#FCE100",
    "log_success": "#6CCB5F",
    "log_info": "#60CDFF",
    "log_json_key": "#99EBFF",

    # -- Diff highlighter ------------------------------------------------------
    "diff_add_fg": "#6CCB5F",
    "diff_add_bg": "#243419",
    "diff_del_fg": "#FF99A4",
    "diff_del_bg": "#3E2020",
    "diff_hunk_fg": "#60CDFF",

    # -- Wizard timeline -------------------------------------------------------
    "timeline_pending_bg": "#2D2D2D",
    "timeline_pending_border": "#454545",
    "timeline_pending_fg": "#9E9E9E",
    "timeline_active": "#60CDFF",
    "timeline_active_fg": "#99EBFF",
    "timeline_success": "#6CCB5F",
    "timeline_success_fg": "#6CCB5F",
    "timeline_failed": "#FF99A4",
    "timeline_failed_fg": "#FF99A4",
    "timeline_waiting": "#FCE100",
    "timeline_waiting_fg": "#FCE100",

    # -- Toast notification ----------------------------------------------------
    "toast_surface_bg": "#2C2C2C",
    "toast_border": "#3D3D3D",
    "toast_fg": "#FFFFFF",
    "toast_shadow": "rgba(0, 0, 0, 0.36)",
    "toast_success_bg": "#0F7B0F",
    "toast_warning_bg": "#9D5D00",
    "toast_error_bg": "#C42B1C",

    # -- Split status active row -----------------------------------------------
    "bg_split_row_current": "#353535",
    "fg_split_row_current": "#FFFFFF",
}


def tokens_for_theme(effective_theme: str) -> dict[str, str]:
    """Return the token dict for the given effective theme name."""
    if effective_theme == "dark":
        return dict(DARK_TOKENS)
    return dict(LIGHT_TOKENS)
