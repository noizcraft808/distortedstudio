"""
64-bit Float Hip-Hop Automated Mixing & Mastering DSP Engine
Supports: Trap, Drill, Jersey Club, RnB, Boom Bap, Sexy Drill
"""

from .io_prep import AudioStem, load_audio_64bit, save_wav, prepare_stems
from .musical_analysis import analyze_musical_features, auto_detect_genre, classify_stem_role, detect_808_pitch
from .gain_staging import compute_k_weighted_lufs, gain_stage_stems
from .channel_fx import process_channel_by_role, align_kick_808, process_buses, process_buses_and_aux, stage_pre_master_headroom, VOCAL_ROLES
from .masking_spatial import compute_masking_matrix, apply_dynamic_demasking, process_spatial_stage
from .automation_master_qc import (
    GENRE_PROFILES,
    apply_section_automation,
    match_reference_track,
    master_bus_process,
    run_quality_control,
    compute_commercial_readiness_score,
)
from .advanced_intelligence import (
    BUILTIN_REFERENCES,
    ProducerDNA,
    analyze_groove_microtiming,
    apply_anti_fatigue_variations,
    apply_missing_fundamental,
    codec_aware_compensate,
    compute_loop_fatigue,
    detect_hero_elements,
    extract_hook_preview,
    generate_three_characters,
    psychoacoustic_analysis,
    run_diagnostic_advisor,
    select_builtin_reference,
    separate_stems_confidence,
)
from .shape_and_immersive import (
    apply_mono_safe_immersive,
    apply_section_lighting,
    compute_shape_profile,
    enforce_mono_first_gate,
    resolve_shape_collisions,
)
from .loudness_808_fatigue import (
    compute_harshness_map,
    detect_bpm_ambiguity,
    detect_lossy_source,
    dynamic_subsonic_filter,
    key_aware_resonance_check,
    linkwitz_riley_crossover,
    multi_codec_test,
    multi_stage_loudness_and_punch_guard,
    oversampled_band_saturation,
    phase_rotation_symmetry,
    process_808_note_by_note,
)
from .taste_analog_layering import (
    PairedMixTasteModel,
    apply_analog_character,
    apply_hit_level_automation,
    layer_or_reinforce_weak_sample,
)
from .mix_refinements_v6 import (
    detect_and_duck_melody_bass_clash,
    detect_baked_fx,
    manage_noise_floor,
    place_producer_tag_smart,
    prepare_loop_ready_export,
    tune_kick_to_808,
)
from .pro_master_dsp import apply_transient_shaper, multiband_glue_compress, lookahead_true_peak_limiter, calibrate_loudness_2pass
from .arrangement_engine import (
    GENRE_ARRANGEMENT_PROFILES,
    apply_tape_stop_effect,
    build_arrangement_plan,
    compute_density_energy_map,
    find_frequency_and_shape_gaps,
    generate_key_aware_midi_suggestions,
)

from .ultra_engine import (
    polyphase_oversample_8x,
    hybrid_phase_crossover,
    transformer_slew_hysteresis,
    velvet_micro_diffusion,
    transient_sustain_split_process,
    elliptical_ms_tilt_sculpt,
    fletcher_munson_contour,
    tpdf_noise_shaped_dither,
    sub_harmonic_phase_lock,
    vocal_air_pocket_carve,
)

__all__ = [
    "polyphase_oversample_8x",
    "hybrid_phase_crossover",
    "transformer_slew_hysteresis",
    "velvet_micro_diffusion",
    "transient_sustain_split_process",
    "elliptical_ms_tilt_sculpt",
    "fletcher_munson_contour",
    "tpdf_noise_shaped_dither",
    "sub_harmonic_phase_lock",
    "vocal_air_pocket_carve",

    "AudioStem",
    "load_audio_64bit",
    "save_wav",
    "prepare_stems",
    "analyze_musical_features",
    "classify_stem_role",
    "auto_detect_genre",
    "detect_808_pitch",
    "compute_k_weighted_lufs",
    "gain_stage_stems",
    "process_channel_by_role",
    "align_kick_808",
    "process_buses",
    "process_buses_and_aux",
    "stage_pre_master_headroom",
    "VOCAL_ROLES",
    "compute_masking_matrix",
    "apply_dynamic_demasking",
    "process_spatial_stage",
    "GENRE_PROFILES",
    "apply_section_automation",
    "match_reference_track",
    "master_bus_process",
    "run_quality_control",
    "BUILTIN_REFERENCES",
    "ProducerDNA",
    "analyze_groove_microtiming",
    "apply_anti_fatigue_variations",
    "apply_missing_fundamental",
    "codec_aware_compensate",
    "compute_loop_fatigue",
    "detect_hero_elements",
    "extract_hook_preview",
    "generate_three_characters",
    "psychoacoustic_analysis",
    "run_diagnostic_advisor",
    "select_builtin_reference",
    "separate_stems_confidence",
    "apply_mono_safe_immersive",
    "apply_section_lighting",
    "compute_shape_profile",
    "enforce_mono_first_gate",
    "resolve_shape_collisions",
    "compute_harshness_map",
    "detect_bpm_ambiguity",
    "detect_lossy_source",
    "dynamic_subsonic_filter",
    "key_aware_resonance_check",
    "linkwitz_riley_crossover",
    "multi_codec_test",
    "multi_stage_loudness_and_punch_guard",
    "oversampled_band_saturation",
    "phase_rotation_symmetry",
    "process_808_note_by_note",
    "PairedMixTasteModel",
    "apply_analog_character",
    "apply_hit_level_automation",
    "layer_or_reinforce_weak_sample",
    "detect_and_duck_melody_bass_clash",
    "detect_baked_fx",
    "manage_noise_floor",
    "place_producer_tag_smart",
    "prepare_loop_ready_export",
    "tune_kick_to_808",
    "GENRE_ARRANGEMENT_PROFILES",
    "apply_tape_stop_effect",
    "build_arrangement_plan",
    "compute_density_energy_map",
    "find_frequency_and_shape_gaps",
    "generate_key_aware_midi_suggestions",
]

from .ultra_engine import (
    fast_fft_convolve_stereo,
    match_reference_spectrum_and_dynamics,
    rebalance_stereo_master,
    suppress_spectral_resonances,
    dynamic_sub_and_vocal_pocket,
    parallel_drum_glue,
    dynamic_mud_and_air,
    cognitive_auditory_eq,
    spectral_stem_unmasking,
    spectral_transient_sculptor,
    pro_clip_and_limit,
    micro_depth_stage,
    sub_sample_phase_lock,
    perceptual_stem_balancer,
    oversampled_analog_mojo,
    ms_sculpt_and_bass_anchor,
    ear_fatigue_spectral_guard,
    closed_loop_master_converge,
    visceral_sub_and_punch,
    crystal_clarity_exciter,
    binaural_hrtf_render_audio,
    apple_spatial_binaural_stage,
)

from .vocal_engine import (
    analyze_vocal_melodyne_notes,
    carve_dynamic_vocal_pocket_on_stems,
    analyze_vocal_presence,
    apply_melodyne_and_autotune,
    is_true_vocal_recording,
    process_vocal_recording_chain,
)
from .stem_separator import separate_stereo_to_4stems

from .vocal_arrangement import (
    analyze_vocal_arrangement_suggestions,
    apply_vocal_arrangement_fx,
    quantize_vocal_to_beat_grid,
    align_vocal_stacks_vocalign,
    apply_vocal_punchline_beat_drop,
    generate_key_aware_midi_bytes,
)

from .commercial_plus import (
    fix_out_of_key_808,
    apply_spectral_noise_print,
    apply_strip_silence_zero_click,
    synthesize_sub_octave_body,
    apply_z_axis_depth_staging,
    apply_adlib_auto_pan_throw,
    generate_mastering_certificate_pdf,
)

from .next_horizon import (
    resynthesize_drums_and_808,
    generate_dolby_atmos_adm_bwf,
)

from .security_shield import (
    PRODUCTION_STRICT,
    get_device_hwid,
    detect_debugger_or_tamper,
    seal_session_vault,
    unseal_session_vault,
    verify_signed_license_token,
)

from .daw_bridge import (
    detect_running_daws,
    scan_bridge_folder,
    parse_reaper_rpp,
    open_folder_in_os,
    classify_stem_by_dsp,
    get_default_bridge_dir,
    parse_ableton_als,
    parse_fl_studio_flp,
    analyze_channel_baked_fx,
)

from .flagship_master_suite import (
    CONSOLE_PROFILES,
    apply_dynamic_resonance_suppressor,
    apply_perceptual_tonal_balance,
    apply_console_tape_character,
    audit_streaming_platforms,
    generate_ai_mix_assistant_plan,
)
