//! Post-quantization anti-aliasing sliver, ink gap-closing, region palette
//! consolidation, and false-hue cleanup modules for limited-color tracing.

mod color_math;
mod dehalo;
mod despike;
mod gray_halo;
mod hatch_restore;
mod ink_gaps;
mod ink_merge;
mod neutral_aa;
mod pathref_gate;
mod region_palette;
mod slivers;
mod smooth_walls;
mod stray_islands;
mod svg_post;

pub(crate) use dehalo::{dehalo_against_original, dehalo_structural};
pub(crate) use despike::despike_labels_topology_safe;
pub use gray_halo::{
    clean_ink_white_gray_halos_rgba, is_gray_halo_color, should_drop_gray_halo_path,
};
pub use hatch_restore::{HatchRestoreReport, HatchStroke, restore_comic_hatching_rgba};
pub(crate) use ink_gaps::{
    close_ink_gaps_mask, close_ink_outline_breaks, close_small_ink_breaks_rgba,
};
pub(crate) use ink_merge::{
    merge_dirty_ink_and_twin_swatches, merge_split_dark_ink_outlines, merge_tiny_fringe_swatches,
    surviving_swatches,
};
pub(crate) use neutral_aa::{guard_ink_white_seams_only, guard_neutral_ink_white_aa};
pub use pathref_gate::{
    RefinerWindow, rdp_simplify, select_jaggy_refiner_windows,
    select_jaggy_refiner_windows_unlocked,
};
pub(crate) use region_palette::{consolidate_quantized_by_dark_walls, consolidate_region_palettes};
pub(crate) use slivers::{
    absorb_enclosed_counter_false_hues, absorb_slivers_and_false_hues, absorb_thin_enclosed_slivers,
    apply_cleaned_labels, denoise_contrast_aware, recenter_palette_to_rich_interiors,
    snap_washed_distorted_regions,
};
pub(crate) use smooth_walls::smooth_region_labels_inside_walls;
pub(crate) use stray_islands::absorb_stray_islands_in_ink_regions;
pub use svg_post::{SvgPostConfig, SvgPostStats, inspect_svg_stats, optimize_svg_geometry_and_colors};
