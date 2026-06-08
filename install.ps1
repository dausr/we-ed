# WE-ED-IT 1-Klick-Installation für Windows
# PowerShell-Skript – Rechtsklick "Mit PowerShell ausführen" oder:
# powershell -ExecutionPolicy Bypass -File install.ps1

$ErrorActionPreference = "Stop"

$ProjectRoot = "WE-ED-IT"
Write-Host "🚀 Erstelle Projektordner $ProjectRoot ..."
New-Item -ItemType Directory -Force -Path "$ProjectRoot\presets", "$ProjectRoot\output" | Out-Null
Set-Location $ProjectRoot

# ------------------------------------------------------------
# requirements.txt
# ------------------------------------------------------------
Write-Host "📄 Schreibe requirements.txt ..."
@"
librosa
numpy
scipy
mutagen
soundfile
audioread
ffmpeg-python
tqdm
opencv-python
"@ | Out-File -Encoding UTF8 requirements.txt

Write-Host "🐍 Installiere Python-Abhängigkeiten ..."
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { pip3 install -r requirements.txt }

# ------------------------------------------------------------
# audio_analyzer.py
# ------------------------------------------------------------
Write-Host "📁 Erstelle audio_analyzer.py ..."
@"
import librosa
import numpy as np
import mutagen
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class AudioFeatures:
    beats: np.ndarray
    tempo: float
    bass_envelope: np.ndarray
    stab_times: List[float]
    sections: List[Tuple[float, float, str]]
    semantic_vector: np.ndarray

def analyze_mp3(mp3_path: str) -> AudioFeatures:
    y, sr = librosa.load(mp3_path, sr=22050)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bass_mask = (freqs >= 20) & (freqs <= 120)
    bass_energy = np.mean(S[bass_mask, :], axis=0)
    bass_times = librosa.frames_to_time(np.arange(len(bass_energy)), sr=sr, hop_length=512)
    bass_envelope = np.column_stack((bass_times, bass_energy / (np.max(bass_energy) + 1e-8)))
    
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    rms_long = np.convolve(rms, np.ones(10)/10, mode='same')
    peak_ratio = rms / (rms_long + 1e-8)
    stab_thresh = 4.0
    stab_frames = np.where(peak_ratio > stab_thresh)[0]
    stab_times = rms_times[stab_frames].tolist()
    
    duration = len(y) / sr
    sections = [
        (0, duration*0.2, "intro"),
        (duration*0.2, duration*0.4, "verse"),
        (duration*0.4, duration*0.7, "chorus"),
        (duration*0.7, duration, "outro")
    ]
    
    try:
        audio = mutagen.File(mp3_path)
        genre = audio.tags.get('TCON', ['Unknown'])[0] if audio and hasattr(audio, 'tags') else 'Unknown'
        mood = audio.tags.get('TMOO', ['Unknown'])[0] if audio and hasattr(audio, 'tags') else 'Unknown'
    except:
        genre, mood = 'Unknown', 'Unknown'
    
    genre_map = {'Rock': [1,0,0,0], 'Pop': [0,1,0,0], 'Electronic': [0,0,1,0], 'Hip-Hop': [0,0,0,1]}
    mood_map = {'Happy': [1,0,0,0], 'Sad': [0,1,0,0], 'Energetic': [0,0,1,0], 'Calm': [0,0,0,1]}
    gv = genre_map.get(genre, [0,0,0,0])
    mv = mood_map.get(mood, [0,0,0,0])
    semantic_vector = np.array(gv + mv + [tempo/200.0])
    
    return AudioFeatures(
        beats=beat_times,
        tempo=tempo,
        bass_envelope=bass_envelope,
        stab_times=stab_times,
        sections=sections,
        semantic_vector=semantic_vector
    )
"@ | Out-File -Encoding UTF8 audio_analyzer.py

# ------------------------------------------------------------
# clip_pool.py
# ------------------------------------------------------------
Write-Host "📁 Erstelle clip_pool.py ..."
@"
import os
import cv2
import numpy as np
from scipy.spatial.distance import cosine

class ClipPool:
    def __init__(self, pool_dir):
        self.pool_dir = pool_dir
        self.clips = []
        self.vectors = []
        self.recently_used = []
        self._load_and_analyze()
    
    def _load_and_analyze(self):
        for fname in os.listdir(self.pool_dir):
            if fname.lower().endswith(('.mp4', '.mov', '.avi')):
                path = os.path.join(self.pool_dir, fname)
                vec = self._compute_vector(path)
                self.clips.append(path)
                self.vectors.append(vec)
    
    def _compute_vector(self, clip_path):
        cap = cv2.VideoCapture(clip_path)
        hist_sum = None
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if frame_count % 10 == 0:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
                hist = cv2.normalize(hist, hist).flatten()
                if hist_sum is None:
                    hist_sum = hist
                else:
                    hist_sum += hist
        cap.release()
        if hist_sum is None:
            return np.zeros(64)
        return hist_sum / frame_count
    
    def select_best_clip(self, duration, context_vector, avoid_reuse=True):
        best_idx = -1
        best_sim = -1
        for i, vec in enumerate(self.vectors):
            if avoid_reuse and self.clips[i] in self.recently_used:
                continue
            sim = 1 - cosine(context_vector, vec)
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx == -1:
            best_idx = 0
        chosen = self.clips[best_idx]
        self.recently_used.append(chosen)
        if len(self.recently_used) > 5:
            self.recently_used.pop(0)
        return chosen
"@ | Out-File -Encoding UTF8 clip_pool.py

# ------------------------------------------------------------
# presets/__init__.py
# ------------------------------------------------------------
Write-Host "📁 Erstelle presets/__init__.py ..."
@"
from .gondry import gondry_frame_stutter_echo
from .cunningham import cunningham_bodywarp_glitch
from .jonze import jonze_loose_sync_handheld
from .hogben import hogben_slitscan_rhythm
from .cyriak import cyriak_fractal_tile
from .sigismondi import sigismondi_dark_contrast_bloom
from .deronzier import deronzier_liquid_displacement
from .murai import murai_camera_drift_focus
from .fu import fu_graphic_overlay_punch
from .ikeda import ikeda_spectrogram_video
"@ | Out-File -Encoding UTF8 presets/__init__.py

# ------------------------------------------------------------
# Preset-Funktionen (jede in einer eigenen Datei)
# ------------------------------------------------------------
$presets = @{
    "gondry.py" = @"
import subprocess

def gondry_frame_stutter_echo(input_file, output_file, frame_delay=2, echo_count=3, blend_strength=0.6, crf=18):
    filter_parts = ["[0:v]split[orig]"]
    for i in range(1, echo_count + 1):
        delay = frame_delay * i
        filter_parts.append(f"[orig]trim=start=0,setpts=PTS+{delay}/TB,fade=in:0:0:alpha=1,format=rgba,colorchannelmixer=aa={blend_strength}[e{i}]")
    current = "orig"
    for i in range(1, echo_count + 1):
        next_label = f"merged{i}" if i < echo_count else "out"
        filter_parts.append(f"[{current}][e{i}]overlay[{next_label}]")
        current = next_label
    filter_complex = ";".join(filter_parts)
    cmd = ["ffmpeg", "-y", "-i", input_file, "-filter_complex", filter_complex, "-map", "[out]", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "cunningham.py" = @"
import subprocess

def cunningham_bodywarp_glitch(input_file, output_file, stab_times, warp_intensity=20, chroma_shift=8, flash_duration=0.08, crf=18):
    enable_expr = "+".join([f"between(t,{t},{t+flash_duration})" for t in stab_times]) if stab_times else "0"
    filter_complex = f"[0:v]split[orig][shifted];[shifted]rgbashift=rh={chroma_shift}:rv=0:gh=0:gv=0:bh=0:bv=0[shifted];[shifted]geq=p(X+((random(1)-0.5)*{warp_intensity})):p(Y+((random(1)-0.5)*{warp_intensity})):shortest=1[glitched];[orig][glitched]overlay=enable='{enable_expr}':eof_action=pass[out]"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-filter_complex", filter_complex, "-map", "[out]", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "jonze.py" = @"
import subprocess

def jonze_loose_sync_handheld(input_file, output_file, sway_amount=10, sway_speed=0.5, crf=18):
    vf = f"crop=iw-{sway_amount*2}:ih-{sway_amount*2}:{sway_amount}+{sway_amount}*sin(t*{sway_speed}*2*PI):{sway_amount}+{sway_amount}*cos(t*{sway_speed}*2*PI*0.7)"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "hogben.py" = @"
import subprocess

def hogben_slitscan_rhythm(input_file, output_file, beat_bpm=120, slit_width=0.3, bar_color="black@0.95", crf=18):
    phase_expr = f"(t*{beat_bpm}/60)%1"
    vf = f"drawbox=x=0:y=ih*{1-slit_width}*{phase_expr}:w=iw:h=ih*{slit_width}:color={bar_color}:t=fill,drawbox=x=iw*{1-slit_width}*{phase_expr}:y=0:w=iw*{slit_width}:h=ih:color={bar_color}:t=fill"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "cyriak.py" = @"
import subprocess

def cyriak_fractal_tile(input_file, output_file, zoom_step=0.5, base_opacity=0.6, crf=18):
    z = zoom_step / 2.0
    filter_complex = f"[0:v]split[orig][small];[small]scale=iw*{z}:ih*{z}:flags=lanczos,tile=2x2[grid];[orig][grid]blend=all_mode=screen:all_opacity={base_opacity},format=yuv420p[out]"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-filter_complex", filter_complex, "-map", "[out]", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "sigismondi.py" = @"
import subprocess

def sigismondi_dark_contrast_bloom(input_file, output_file, contrast=1.4, brightness=-0.1, blue_shift=1.2, vignette_strength=0.7, crf=18):
    vf = f"eq=brightness={brightness}:contrast={contrast},colorbalance=rs=-0.1:gs=-0.1:bs={blue_shift},vignette=angle=PI/4:mode=forward"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "deronzier.py" = @"
import subprocess

def deronzier_liquid_displacement(input_file, output_file, wave_speed=2.0, strength=15.0, crf=18):
    vf = f"geq=p(X+{strength}*sin(Y/30 + t*{wave_speed}*2*PI)):p(Y+{strength}*cos(X/30 + t*{wave_speed}*2*PI)):shortest=1"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "murai.py" = @"
import subprocess

def murai_camera_drift_focus(input_file, output_file, drift_range=50, drift_speed=0.15, crf=18):
    vf = f"crop=iw-{drift_range*2}:ih-{drift_range*2}:{drift_range}+{drift_range}*sin(t*{drift_speed}*2*PI):{drift_range}+{drift_range}*cos(t*{drift_speed}*0.7*2*PI)"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "fu.py" = @"
import subprocess

def fu_graphic_overlay_punch(input_file, output_file, stab_times, rect_size=0.1, text="BEAT!", color="white@0.8", flash_duration=0.1, crf=18):
    enables = "+".join([f"between(t,{t},{t+flash_duration})" for t in stab_times]) if stab_times else "0"
    vf = f"drawbox=x=(iw-iw*{rect_size})/2:y=(ih-ih*{rect_size})/2:w=iw*{rect_size}:h=ih*{rect_size}:color={color}:t=fill:enable='{enables}',drawtext=text='{text}':x=(w-text_w)/2:y=h/2-text_h:fontcolor=black:fontsize=48:enable='{enables}'"
    cmd = ["ffmpeg", "-y", "-i", input_file, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), output_file]
    return cmd
"@
    "ikeda.py" = @"
import subprocess

def ikeda_spectrogram_video(mp3_file, output_video, duration=None, width=1920, height=1080, framerate=25, crf=18):
    args = ["ffmpeg", "-y", "-i", mp3_file, "-filter_complex",
            f"[0:a]showcqt=size={width}x{height}:fps={framerate}:count=1:axis=0:sono_g=4:sono_v=volume:tc=0.33:fontcolor=white:text=0:bar_g=0:volume=1:gamma=5:timeclamp=0.05:attack=0.01:decay=0.1:count=1:fcolor=white:tcolor=white:o=4,format=yuv420p",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf)]
    if duration:
        args.extend(["-t", str(duration)])
    args.append(output_video)
    return args
"@
}

foreach ($file in $presets.Keys) {
    Write-Host "📁 Erstelle presets/$file ..."
    $presets[$file] | Out-File -Encoding UTF8 "presets/$file"
}

# ------------------------------------------------------------
# director.py
# ------------------------------------------------------------
Write-Host "📁 Erstelle director.py ..."
@"
import json
import os
import subprocess
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from audio_analyzer import analyze_mp3, AudioFeatures
from clip_pool import ClipPool
from presets import (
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
)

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
}

@dataclass
class Segment:
    start: float
    end: float
    clip_path: str
    preset_name: str
    preset_params: dict
    stab_times: List[float]

class MusicVideoDirector:
    def __init__(self, mp3_path, clip_pool_dir, output_dir="./output"):
        self.mp3_path = mp3_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.clip_pool = ClipPool(clip_pool_dir)
        self.audio: Optional[AudioFeatures] = None
        self.presets = self._load_presets()
        self.edl: List[Segment] = []

    def _load_presets(self):
        with open("presets.json", "r") as f:
            presets = json.load(f)
        for p in presets:
            p["function"] = function_map[p["function"]]
        return presets

    def analyze_audio(self):
        self.audio = analyze_mp3(self.mp3_path)

    def _get_energy(self, start, duration):
        envelope = self.audio.bass_envelope
        times, vals = envelope[:, 0], envelope[:, 1]
        mask = (times >= start) & (times <= start + duration)
        return np.mean(vals[mask]) if np.any(mask) else 0.0

    def _get_bass_intensity(self, start, duration):
        return self._get_energy(start, duration)

    def _get_beat_regularity(self, start, duration):
        beats = self.audio.beats
        mask = (beats >= start) & (beats <= start + duration)
        if np.sum(mask) < 2:
            return 0.0
        diffs = np.diff(beats[mask])
        return 1.0 / (1.0 + np.std(diffs))

    def _get_context(self, sec_start, sec_duration, section_label):
        rel_stab = [t - sec_start for t in self.audio.stab_times
                    if sec_start <= t <= sec_start + sec_duration]
        return {
            "section": section_label,
            "energy": self._get_energy(sec_start, sec_duration),
            "bass_intensity": self._get_bass_intensity(sec_start, sec_duration),
            "stab_present": len(rel_stab) > 0,
            "beat_regularity": self._get_beat_regularity(sec_start, sec_duration),
            "spectral_flatness": 0.5,
            "mood_valence": 0.5,
            "spectral_centroid": 2000 if section_label == "chorus" else 1000,
            "harmony_density": 0.5,
            "beat_strength": 0.5,
        }

    def create_edit_decision_list(self):
        for start, end, label in self.audio.sections:
            duration = end - start
            context = self._get_context(start, duration, label)
            stab_times = [t - start for t in self.audio.stab_times if start <= t <= end]
            clip = self.clip_pool.select_best_clip(duration, self.audio.semantic_vector)
            preset, params = self._select_preset(context)
            self.edl.append(Segment(start, end, clip, preset["name"], params, stab_times))

    def _select_preset(self, context):
        candidates = []
        for p in self.presets:
            if self._check_rules(p["activation_rule"]["must"], context):
                score = self._score_should(p["activation_rule"].get("should", []), context)
                candidates.append((score, p))
        if not candidates:
            candidates = [(0, self.presets[0])]
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0][1]
        params = best["params"].copy()
        if "modulation" in best:
            mod = best["modulation"]
            if "warp_intensity" in mod and "energy" in context:
                params["warp_intensity"] = 15 + context["energy"] * 15
            if "chroma_shift" in mod and "bass_intensity" in context:
                params["chroma_shift"] = 4 + context["bass_intensity"] * 8
        return best, params

    def _check_rules(self, rules, context):
        for rule in rules:
            feat = rule["feature"]
            if feat not in context:
                return False
            val = context[feat]
            op = rule["op"]
            target = rule["value"]
            if op == "==" and val != target:
                return False
            if op == ">" and not val > target:
                return False
            if op == "<" and not val < target:
                return False
            if op == "in" and val not in target:
                return False
            if op == "between" and not (target[0] <= val <= target[1]):
                return False
        return True

    def _score_should(self, rules, context):
        score = 0
        for rule in rules:
            feat = rule["feature"]
            if feat in context and context[feat] == rule["value"]:
                score += 1
        return score

    def render_segment(self, seg: Segment, idx: int) -> str:
        trimmed = os.path.join(self.output_dir, f"seg_{idx}_trimmed.mp4")
        dur = seg.end - seg.start
        subprocess.run([
            "ffmpeg", "-y", "-i", seg.clip_path,
            "-t", str(dur), "-c:v", "libx264", "-preset", "fast", "-crf", "18", trimmed
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        func = None
        for p in self.presets:
            if p["name"] == seg.preset_name:
                func = p["function"]
                break
        if not func:
            raise ValueError(f"Preset {seg.preset_name} nicht gefunden")

        out = os.path.join(self.output_dir, f"seg_{idx}_fx.mp4")
        if seg.preset_name == "SpectroVisionPure":
            cmd = func(mp3_file=self.mp3_path, output_video=out, duration=dur)
        else:
            cmd = func(input_file=trimmed, output_file=out,
                       stab_times=seg.stab_times, **seg.preset_params)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out

    def concat_final_video(self, seg_files, output_name):
        list_file = os.path.join(self.output_dir, "concat.txt")
        with open(list_file, "w") as f:
            for sf in seg_files:
                f.write(f"file '{sf}'\n")
        temp = os.path.join(self.output_dir, "temp_combined.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", temp
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        final = self._versioned_filename(output_name)
        subprocess.run([
            "ffmpeg", "-y", "-i", temp, "-i", self.mp3_path,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-map", "0:v:0", "-map", "1:a:0", final
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return final

    def _versioned_filename(self, base):
        name, ext = os.path.splitext(base)
        i = 2
        path = os.path.join(self.output_dir, base)
        while os.path.exists(path):
            path = os.path.join(self.output_dir, f"{name}_v{i}{ext}")
            i += 1
        return path

    def run(self, output_name="musicvideo.mp4"):
        self.analyze_audio()
        self.create_edit_decision_list()
        rendered = []
        for i, seg in enumerate(self.edl):
            rendered.append(self.render_segment(seg, i))
        final = self.concat_final_video(rendered, output_name)
        print(f"✅ Fertig: {final}")
        return final
"@ | Out-File -Encoding UTF8 director.py

# ------------------------------------------------------------
# main.py
# ------------------------------------------------------------
Write-Host "📁 Erstelle main.py ..."
@"
import argparse
from director import MusicVideoDirector

def main():
    p = argparse.ArgumentParser(description="WE-ED-IT: Automatischer Musikvideo-Regisseur")
    p.add_argument("mp3", help="MP3-Datei")
    p.add_argument("clips", help="Ordner mit Videoclips")
    p.add_argument("-o", "--output", default="./output", help="Ausgabeordner")
    p.add_argument("-n", "--name", default="musicvideo.mp4", help="Dateiname des finalen Videos")
    args = p.parse_args()
    director = MusicVideoDirector(args.mp3, args.clips, args.output)
    director.run(args.name)

if __name__ == "__main__":
    main()
"@ | Out-File -Encoding UTF8 main.py

# ------------------------------------------------------------
# presets.json
# ------------------------------------------------------------
Write-Host "📁 Erstelle presets.json ..."
@"
[
  {
    "name": "FrameStutterEcho",
    "artist": "Michel Gondry",
    "tags": ["gondry", "stutter", "mechanical", "beat", "low_energy"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "==", "value": "verse"},
        {"feature": "beat_regularity", "op": ">", "value": 0.8},
        {"feature": "energy", "op": "<", "value": 0.4}
      ]
    },
    "function": "gondry_frame_stutter_echo",
    "params": {"frame_delay": 2, "echo_count": 3, "blend_strength": 0.6}
  },
  {
    "name": "BodyWarpGlitch",
    "artist": "Chris Cunningham",
    "tags": ["cunningham", "glitch", "stab", "high_energy", "industrial"],
    "activation_rule": {
      "must": [
        {"feature": "stab_present", "op": "==", "value": true},
        {"feature": "energy", "op": ">", "value": 0.75}
      ]
    },
    "function": "cunningham_bodywarp_glitch",
    "params": {"warp_intensity": 20, "chroma_shift": 8, "flash_duration": 0.08}
  },
  {
    "name": "LooseSyncHandheld",
    "artist": "Spike Jonze",
    "tags": ["jonze", "handheld", "organic", "verse", "mid_energy"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "==", "value": "verse"},
        {"feature": "energy", "op": "between", "value": [0.3, 0.65]}
      ]
    },
    "function": "jonze_loose_sync_handheld",
    "params": {"sway_amount": 10, "sway_speed": 0.5}
  },
  {
    "name": "SlitScanRhythm",
    "artist": "Ruth Hogben",
    "tags": ["hogben", "slit", "geometric", "minimal", "breakdown"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "in", "value": ["intro", "bridge"]},
        {"feature": "spectral_flatness", "op": ">", "value": 0.3}
      ]
    },
    "function": "hogben_slitscan_rhythm",
    "params": {"slit_width": 0.3, "bar_color": "black@0.95"}
  },
  {
    "name": "FractalEchoTiling",
    "artist": "Cyriak",
    "tags": ["cyriak", "psychedelic", "fractal", "chaotic", "chorus", "high_energy"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "==", "value": "chorus"},
        {"feature": "energy", "op": ">", "value": 0.8},
        {"feature": "bass_intensity", "op": ">", "value": 0.7}
      ]
    },
    "function": "cyriak_fractal_tile",
    "params": {"zoom_step": 0.5, "base_opacity": 0.6}
  },
  {
    "name": "DarkContrastBloom",
    "artist": "Floria Sigismondi",
    "tags": ["sigismondi", "dark", "dramatic", "contrast", "slow", "outro"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "in", "value": ["outro", "bridge"]},
        {"feature": "mood_valence", "op": "<", "value": 0.3}
      ]
    },
    "function": "sigismondi_dark_contrast_bloom",
    "params": {"contrast": 1.4, "brightness": -0.1, "blue_shift": 1.2, "vignette_strength": 0.7}
  },
  {
    "name": "LiquidReactDisplacement",
    "artist": "Quentin Deronzier",
    "tags": ["deronzier", "liquid", "displacement", "ambient", "melodic"],
    "activation_rule": {
      "must": [
        {"feature": "spectral_centroid", "op": "<", "value": 1500},
        {"feature": "harmony_density", "op": ">", "value": 0.5}
      ]
    },
    "function": "deronzier_liquid_displacement",
    "params": {"wave_speed": 2.0, "strength": 15.0}
  },
  {
    "name": "CameraDriftFocus",
    "artist": "Hiro Murai",
    "tags": ["murai", "slowdrift", "cinematic", "verse", "symbolic"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "==", "value": "verse"},
        {"feature": "beat_strength", "op": "<", "value": 0.4},
        {"feature": "energy", "op": "<", "value": 0.5}
      ]
    },
    "function": "murai_camera_drift_focus",
    "params": {"drift_range": 50, "drift_speed": 0.15}
  },
  {
    "name": "GraphicOverlayPunch",
    "artist": "Warren Fu",
    "tags": ["fu", "graphic", "comic", "stab", "pop", "funky"],
    "activation_rule": {
      "must": [
        {"feature": "stab_present", "op": "==", "value": true},
        {"feature": "spectral_centroid", "op": ">", "value": 3000}
      ]
    },
    "function": "fu_graphic_overlay_punch",
    "params": {"rect_size": 0.1, "text": "BEAT!", "color": "white@0.8", "flash_duration": 0.1}
  },
  {
    "name": "SpectroVisionPure",
    "artist": "Ryoji Ikeda",
    "tags": ["ikeda", "spectrogram", "minimal", "glitch", "ambient", "outro"],
    "activation_rule": {
      "must": [
        {"feature": "section", "op": "in", "value": ["intro", "outro"]},
        {"feature": "spectral_flatness", "op": "<", "value": 0.15}
      ]
    },
    "function": "ikeda_spectrogram_video",
    "params": {"width": 1920, "height": 1080, "framerate": 25}
  }
]
"@ | Out-File -Encoding UTF8 presets.json

Write-Host ""
Write-Host "🎉 WE-ED-IT ist fertig installiert!"
Write-Host "Stelle sicher, dass ffmpeg im PATH ist (winget install ffmpeg)."
Write-Host "Starte mit: python main.py dein_song.mp3 dein_clip_ordner -n ergebnis.mp4"
Write-Host ""
Write-Host "Drücke eine beliebige Taste, um zu beenden..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")