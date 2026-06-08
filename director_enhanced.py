"""
Integrated director with enhanced components.
Replaces original director.py with semantic clip selection, transitions, and aspect ratio handling.
"""

import json
import os
import subprocess
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
import logging

from audio_analyzer_enhanced import analyze_mp3, AudioFeatures
from enhanced_clip_pool import EnhancedClipPool
from transitions import TransitionEffects, AspectRatioHandler
from presets_fixed import (
    gondry_frame_stutter_echo,
    cunningham_bodywarp_glitch,
    jonze_loose_sync_handheld,
    hogben_slitscan_rhythm,
    cyriak_fractal_tile,
    sigismondi_dark_contrast_bloom,
    deronzier_liquid_displacement,
    murai_camera_drift_focus,
    fu_graphic_overlay_punch,
    ikeda_spectrogram_video,
    bass_wobble_zoom,
    beat_stutter_repeat,
    color_shift_wave
)

logger = logging.getLogger(__name__)

function_map = {
    "gondry_frame_stutter_echo": gondry_frame_stutter_echo,
    "cunningham_bodywarp_glitch": cunningham_bodywarp_glitch,
    "jonze_loose_sync_handheld": jonze_loose_sync_handheld,
    "hogben_slitscan_rhythm": hogben_slitscan_rhythm,
    "cyriak_fractal_tile": cyriak_fractal_tile,
    "sigismondi_dark_contrast_bloom": sigismondi_dark_contrast_bloom,
    "deronzier_liquid_displacement": deronzier_liquid_displacement,
    "murai_camera_drift_focus": murai_camera_drift_focus,
    "fu_graphic_overlay_punch": fu_graphic_overlay_punch,
    "ikeda_spectrogram_video": ikeda_spectrogram_video,
    "bass_wobble_zoom": bass_wobble_zoom,
    "beat_stutter_repeat": beat_stutter_repeat,
    "color_shift_wave": color_shift_wave,
}


@dataclass
class Segment:
    """Video segment with timing, clip, preset, and effects."""
    start: float
    end: float
    clip_path: str
    preset_name: str
    preset_params: dict
    stab_times: List[float]
    transition_type: str = "crossfade"  # Type of transition to next segment


class EnhancedMusicVideoDirector:
    """
    Enhanced director using semantic clip selection, intelligent transitions,
    and proper aspect ratio handling.
    """
    
    def __init__(self, mp3_path: str, clip_pool_dir: str, output_dir: str = "./output",
                 use_transitions: bool = True, target_width: int = 1920, 
                 target_height: int = 1080):
        """
        Initialize enhanced director.
        
        Args:
            mp3_path: Path to MP3 file
            clip_pool_dir: Directory containing video clips
            output_dir: Output directory for videos
            use_transitions: Enable advanced transitions between segments
            target_width: Target video width (default 1920 for 16:9)
            target_height: Target video height (default 1080 for 16:9)
        """
        self.mp3_path = mp3_path
        self.output_dir = output_dir
        self.use_transitions = use_transitions
        self.target_width = target_width
        self.target_height = target_height
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.clip_pool = EnhancedClipPool(clip_pool_dir, cache_vectors=True)
        self.audio: Optional[AudioFeatures] = None
        self.presets = self._load_presets()
        self.edl: List[Segment] = []
        
        logger.info(f"Director initialized: {mp3_path} -> {output_dir}")
    
    def _load_presets(self) -> list:
        """Load preset definitions from presets.json."""
        try:
            with open("presets.json", "r") as f:
                presets = json.load(f)
            for p in presets:
                p["function"] = function_map.get(p["function"])
            return presets
        except FileNotFoundError:
            logger.warning("presets.json not found, using defaults")
            return []
    
    def analyze_audio(self):
        """Analyze MP3 for beats, energy, sections, etc."""
        logger.info(f"Analyzing audio: {self.mp3_path}")
        self.audio = analyze_mp3(self.mp3_path)
        logger.info(
            f"Found {len(self.audio.sections)} sections, "
            f"{len(self.audio.stab_times)} stabs, "
            f"tempo: {self.audio.tempo:.1f} BPM"
        )
    
    def _get_audio_context(self, start: float, duration: float, section_label: str) -> dict:
        """Extract audio context for a segment."""
        mask_times = (self.audio.bass_envelope[:, 0] >= start) & \
                     (self.audio.bass_envelope[:, 0] <= start + duration)
        energy = np.mean(self.audio.bass_envelope[mask_times, 1]) if np.any(mask_times) else 0.5
        
        mask_beats = (self.audio.beats >= start) & (self.audio.beats <= start + duration)
        beat_count = np.sum(mask_beats)
        beat_regularity = 1.0 / (1.0 + np.std(np.diff(self.audio.beats[mask_beats]))) \
                         if beat_count > 1 else 0.5
        
        mask_spectral = (np.arange(len(self.audio.spectral_centroid)) * 512 / 22050) >= start
        mask_spectral &= (np.arange(len(self.audio.spectral_centroid)) * 512 / 22050) <= start + duration
        spectral_centroid = np.mean(self.audio.spectral_centroid[mask_spectral]) if np.any(mask_spectral) else 2000
        
        stab_present = any(start <= t <= start + duration for t in self.audio.stab_times)
        
        return {
            "section": section_label,
            "energy": energy,
            "bass_intensity": energy,
            "stab_present": stab_present,
            "beat_regularity": beat_regularity,
            "spectral_centroid": spectral_centroid,
            "color_vector": self.audio.semantic_vector[:64] if len(self.audio.semantic_vector) >= 64 else np.zeros(64),
            "mood_vector": self.audio.semantic_vector
        }
    
    def create_edit_decision_list(self):
        """Create segment list with intelligent clip/preset selection."""
        logger.info("Creating edit decision list...")
        
        for start, end, label in self.audio.sections:
            duration = end - start
            
            # Get audio context
            context = self._get_audio_context(start, duration, label)
            
            # Select best clip from pool using semantic matching
            clip = self.clip_pool.select_best_clip(
                duration=duration,
                audio_context=context,
                mood_vector=self.audio.semantic_vector,
                avoid_reuse=True,
                top_k=3
            )
            
            # Select preset based on audio features
            preset, params = self._select_preset(context)
            
            # Get stab times relative to segment
            stab_times = [t - start for t in self.audio.stab_times 
                         if start <= t <= end]
            
            # Determine transition type
            transition_type = self._select_transition_type(context)
            
            segment = Segment(
                start=start,
                end=end,
                clip_path=clip,
                preset_name=preset["name"],
                preset_params=params,
                stab_times=stab_times,
                transition_type=transition_type
            )
            
            self.edl.append(segment)
            logger.info(
                f"Segment: {label:12} | "
                f"Clip: {os.path.basename(clip):30} | "
                f"Preset: {preset['name']:25} | "
                f"Transition: {transition_type}"
            )
    
    def _select_preset(self, context: dict) -> tuple:
        """Select best preset based on audio context."""
        candidates = []
        
        for p in self.presets:
            if self._check_rules(p.get("activation_rule", {}).get("must", []), context):
                score = self._score_should(p.get("activation_rule", {}).get("should", []), context)
                candidates.append((score, p))
        
        if not candidates:
            candidates = [(0, self.presets[0])] if self.presets else [(0, {"name": "default", "params": {}})]
        
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0][1]
        
        params = best.get("params", {}).copy()
        
        # Dynamic parameter modulation based on energy
        if context.get("energy", 0.5) > 0.7:
            if "warp_intensity" in params:
                params["warp_intensity"] = int(20 + context["energy"] * 10)
            if "intensity" in params:
                params["intensity"] = 0.8 + context["energy"] * 0.2
        
        return best, params
    
    def _select_transition_type(self, context: dict) -> str:
        """Select transition effect based on section."""
        section = context.get("section", "verse")
        energy = context.get("energy", 0.5)
        
        if section == "chorus" and energy > 0.7:
            return "morph"  # Dynamic morph for high-energy choruses
        elif context.get("stab_present"):
            return "beat_sync"  # Beat-sync cuts on stabs
        elif energy < 0.4:
            return "fade"  # Smooth fade for low-energy sections
        else:
            return "crossfade"  # Default smooth crossfade
    
    def _check_rules(self, rules: list, context: dict) -> bool:
        """Check if context matches all rules."""
        for rule in rules:
            feat = rule.get("feature")
            if feat not in context:
                return False
            
            val = context[feat]
            op = rule.get("op")
            target = rule.get("value")
            
            if op == "==" and val != target:
                return False
            elif op == ">" and not val > target:
                return False
            elif op == "<" and not val < target:
                return False
            elif op == "in" and val not in target:
                return False
            elif op == "between" and not (target[0] <= val <= target[1]):
                return False
        
        return True
    
    def _score_should(self, rules: list, context: dict) -> int:
        """Score how many optional rules match."""
        score = 0
        for rule in rules:
            feat = rule.get("feature")
            if feat in context and context[feat] == rule.get("value"):
                score += 1
        return score
    
    def render_segment(self, seg: Segment, idx: int) -> str:
        """Render single segment with effects."""
        logger.info(f"[Segment {idx}] Processing...")
        
        duration = seg.end - seg.start
        
        # 1. Trim clip to segment duration
        trimmed = os.path.join(self.output_dir, f"seg_{idx:02d}_trimmed.mp4")
        cmd_trim = [
            "ffmpeg", "-y",
            "-i", seg.clip_path,
            "-t", str(duration),
            "-vf", AspectRatioHandler.get_scale_and_pad_filter(self.target_width, self.target_height),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            trimmed
        ]
        subprocess.run(cmd_trim, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 2. Apply preset effect
        out = os.path.join(self.output_dir, f"seg_{idx:02d}_fx.mp4")
        
        func = function_map.get(seg.preset_name)
        if not func:
            logger.warning(f"Preset {seg.preset_name} not found, using passthrough")
            subprocess.run(
                ["cp", trimmed, out],
                check=True, stdout=subprocess.DEVNULL
            )
        else:
            if seg.preset_name == "ikeda_spectrogram_video":
                cmd = func(mp3_file=self.mp3_path, output_video=out, duration=duration)
            else:
                cmd = func(
                    input_file=trimmed,
                    output_file=out,
                    stab_times=seg.stab_times,
                    **seg.preset_params
                )
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        logger.info(f"[Segment {idx}] ✓ Rendered: {seg.preset_name}")
        return out
    
    def apply_transition(self, prev_seg: str, next_seg: str, output_seg: str, 
                        transition_type: str, duration: float = 0.5):
        """Apply transition between segments."""
        if not self.use_transitions or transition_type == "cut":
            return prev_seg  # No transition, use previous segment as-is
        
        logger.info(f"Applying {transition_type} transition...")
        
        if transition_type == "crossfade":
            cmd = TransitionEffects.crossfade(prev_seg, next_seg, output_seg, duration=duration)
        elif transition_type == "morph":
            cmd = TransitionEffects.morph_transition(prev_seg, next_seg, output_seg, duration=duration)
        elif transition_type == "beat_sync":
            cmd = TransitionEffects.beat_sync_transition(prev_seg, next_seg, output_seg, [], 0, duration=duration)
        elif transition_type == "circle":
            cmd = TransitionEffects.circle_burst_transition(prev_seg, next_seg, output_seg, duration=duration)
        else:
            cmd = TransitionEffects.crossfade(prev_seg, next_seg, output_seg, duration=duration)
        
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_seg
    
    def concat_final_video(self, seg_files: list, output_name: str) -> str:
        """Concatenate all segments into final video."""
        logger.info(f"Concatenating {len(seg_files)} segments...")
        
        list_file = os.path.join(self.output_dir, "concat.txt")
        with open(list_file, "w") as f:
            for sf in seg_files:
                f.write(f"file '{sf}'\n")
        
        temp = os.path.join(self.output_dir, "temp_combined.mp4")
        cmd_concat = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            temp
        ]
        subprocess.run(cmd_concat, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 2. Sync with audio
        final = self._versioned_filename(output_name)
        cmd_mux = [
            "ffmpeg", "-y",
            "-i", temp,
            "-i", self.mp3_path,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-map", "0:v:0", "-map", "1:a:0",
            final
        ]
        subprocess.run(cmd_mux, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        logger.info(f"✓ Final video: {final}")
        return final
    
    def _versioned_filename(self, base: str) -> str:
        """Generate versioned filename to avoid overwrites."""
        name, ext = os.path.splitext(base)
        i = 2
        path = os.path.join(self.output_dir, base)
        
        while os.path.exists(path):
            path = os.path.join(self.output_dir, f"{name}_v{i}{ext}")
            i += 1
        
        return path
    
    def run(self, output_name: str = "musicvideo.mp4") -> str:
        """Execute full music video generation pipeline."""
        logger.info("="*60)
        logger.info("WE-ED-IT: Music Video Generation")
        logger.info("="*60)
        
        # 1. Analyze audio
        self.analyze_audio()
        
        # 2. Create EDL
        self.create_edit_decision_list()
        
        # 3. Render segments
        rendered_segments = []
        for i, seg in enumerate(self.edl):
            rendered_segments.append(self.render_segment(seg, i))
        
        # 4. Concatenate
        final = self.concat_final_video(rendered_segments, output_name)
        
        logger.info("="*60)
        logger.info(f"✓ COMPLETE: {final}")
        logger.info("="*60)
        
        return final


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="WE-ED-IT: Enhanced Music Video Generator")
    parser.add_argument("mp3", help="MP3 file")
    parser.add_argument("clips", help="Directory with video clips")
    parser.add_argument("-o", "--output", default="./output", help="Output directory")
    parser.add_argument("-n", "--name", default="musicvideo.mp4", help="Output filename")
    parser.add_argument("--no-transitions", action="store_true", help="Disable transitions")
    parser.add_argument("--width", type=int, default=1920, help="Video width")
    parser.add_argument("--height", type=int, default=1080, help="Video height")
    
    args = parser.parse_args()
    
    director = EnhancedMusicVideoDirector(
        args.mp3, args.clips, args.output,
        use_transitions=not args.no_transitions,
        target_width=args.width,
        target_height=args.height
    )
    director.run(args.name)


if __name__ == "__main__":
    main()
