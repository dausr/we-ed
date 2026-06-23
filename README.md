# README - WE-ED-IT Enhanced Edition

## 🎬 Automated AI-Powered Music Video Creator

**WE-ED-IT** is a fully automated system that generates cinematic music videos by intelligently syncing video clips to the beat and mood of your music.

### ✨ Key Features

- **🎯 Semantic Clip Matching** - AI selects perfect clips based on mood, energy, and color palettes
- **🎞️ Cinematic Transitions** - 8+ professional transition effects (crossfade, wipe, morph, circle burst, etc.)
- **🔄 Batch Processing** - Generate videos for entire music libraries with checkpoint resumption
- **🎨 Aspect Ratio Protection** - No black bars, intelligent scaling maintains content visibility
- **🎵 Beat Synchronization** - Perfectly timed cuts and effects on beat detection
- **📊 Advanced Audio Analysis** - Spectral features, energy profiling, stab detection
- **🎯 Semantic Vectors** - Multi-dimensional matching (color, motion, brightness, duration)
- **🚀 Single Command** - Generate entire music videos with one command

---

## 🚀 Quick Start

### Installation

```bash
# 1. Clone repository
git clone https://github.com/dausr/we-ed.git
cd we-ed

# 2. Install dependencies
pip install librosa numpy scipy mutagen soundfile audioread ffmpeg-python opencv-python tqdm

# 3. Install FFmpeg
# Windows: winget install ffmpeg
# macOS: brew install ffmpeg
# Linux: sudo apt-get install ffmpeg
```

### Usage

**Single Music Video:**
```bash
python director_enhanced.py song.mp3 ./clips -n output.mp4
```

**Batch Processing (Entire Library):**
```bash
python batch_processor.py ./songs ./clips -o ./output
```

---

## 📂 Architecture

### Core Components

1. **`director_enhanced.py`** - Main orchestrator
   - Audio analysis & section detection
   - Intelligent clip selection
   - Preset activation & parameter tuning
   - Segment rendering & concatenation

2. **`enhanced_clip_pool.py`** - Semantic clip selection
   - 69-dimensional feature vectors
   - Color histogram matching
   - Motion/brightness/saturation analysis
   - Usage frequency balancing
   - Vector caching for performance

3. **`transitions.py`** - Cinematic effects
   - Crossfades (with easing curves)
   - Wipes (8 directions)
   - Morph transitions
   - Circle burst effects
   - Pixelate/lens flare effects
   - Aspect ratio correction

4. **`audio_analyzer_enhanced.py`** - Audio feature extraction
   - Beat tracking & tempo detection
   - Bass envelope analysis (20-120 Hz)
   - Stab/impulse detection
   - Spectral features (centroid, MFCC)
   - Energy profiling
   - Improved section detection
   - Genre/mood extraction from ID3 tags

5. **`presets_fixed.py`** - Visual effects presets
   - 10 director-inspired presets (Gondry, Cunningham, Jonze, etc.)
   - 3 new effects (bass wobble, beat stutter, color wave)
   - Complete FFmpeg filters (no truncation)
   - Dynamic parameter modulation

6. **`batch_processor.py`** - Batch automation
   - Process multiple songs sequentially or parallel
   - Checkpoint system for resumption
   - Retry mechanism for failed files
   - Detailed reporting & logging

---

## 🎯 How It Works

### Pipeline

```
MP3 Input
    ↓
Audio Analysis
  ├─ Beat Detection
  ├─ Bass Envelope
  ├─ Stab Detection
  ├─ Section Detection (intro/verse/chorus/outro)
  └─ Semantic Vector (genre/mood/energy)
    ↓
Create Edit Decision List
  ├─ Section by section
  ├─ Select best clip (semantic matching)
  ├─ Select best preset (rule-based)
  └─ Define transitions
    ↓
Render Segments
  ├─ Scale & pad to 1920x1080
  ├─ Apply visual effect
  ├─ No aspect ratio loss
    ↓
Apply Transitions
  ├─ Crossfade between sections
  ├─ Morph on chorus peaks
  ├─ Beat-sync cuts on stabs
    ↓
Concatenate
  ├─ Merge all segments
  ├─ Sync with original audio
  ├─ Version control (no overwrites)
    ↓
Output Video (16:9 MP4)
```

---

## 💻 CLI Usage

### Single Song
```bash
# Basic
python director_enhanced.py song.mp3 ./clips -n output.mp4

# With options
python director_enhanced.py song.mp3 ./clips \
  -o ./output                 # Output directory
  -n my_video.mp4            # Filename
  --no-transitions           # Disable transitions
  --width 1920               # Custom resolution
  --height 1080
```

### Batch Processing
```bash
# Process entire library
python batch_processor.py ./songs ./clips -o ./output

# Options
python batch_processor.py ./songs ./clips \
  -o ./output               # Output directory
  -w 1                      # Workers (1 = sequential)
  -p                        # Enable parallel (not recommended)
  -r                        # Retry failed files
  --no-resume               # Start fresh

# Resume interrupted job
python batch_processor.py ./songs ./clips -o ./output
# Automatically resumes from .batch_checkpoint.json
```

---

## 🎨 Visual Effects (Presets)

### Director-Inspired Presets

| Effect | Artist | Style | Use Case |
|--------|--------|-------|----------|
| FrameStutterEcho | Michel Gondry | Mechanical stutter | Verses (low energy) |
| BodyWarpGlitch | Chris Cunningham | Glitch distortion | Stabs (high energy) |
| LooseSyncHandheld | Spike Jonze | Handheld camera sway | Verses (organic) |
| SlitScanRhythm | Ruth Hogben | Geometric slit-scan | Intros/Bridges |
| FractalEchoTiling | Cyriak | Psychedelic fractal | Choruses (intense) |
| DarkContrastBloom | Floria Sigismondi | Dark dramatic look | Outros (moody) |
| LiquidReactDisplacement | Quentin Deronzier | Flowing liquid | Ambient sections |
| CameraDriftFocus | Hiro Murai | Cinematic drift | Verses (symbolic) |
| GraphicOverlayPunch | Warren Fu | Comic book punch | Stabs (funky) |
| SpectroVisionPure | Ryoji Ikeda | Spectrogram waves | Intros/Outros |

### New Effects

- **Bass Wobble Zoom** - Bass-reactive zoom pulses from center
- **Beat Stutter Repeat** - Frame repetition on beat hits
- **Color Shift Wave** - Hypnotic hue animation

---

## 🔧 Advanced Configuration

### presets.json

Control when effects are applied:

```json
{
  "name": "BodyWarpGlitch",
  "activation_rule": {
    "must": [
      {"feature": "stab_present", "op": "==", "value": true},
      {"feature": "energy", "op": ">", "value": 0.75}
    ],
    "should": [
      {"feature": "section", "op": "in", "value": ["chorus", "bridge"]}
    ]
  },
  "modulation": {
    "warp_intensity": {"scale": "energy"},
    "chroma_shift": {"scale": "bass_intensity"}
  }
}
```

**Operators**: `==`, `>`, `<`, `between`, `in`

---

## 📊 Feature Extraction

### Audio Features Extracted

```python
features = analyze_mp3("song.mp3")

print(f"Tempo: {features.tempo} BPM")
print(f"Sections: {features.sections}")  # [(start, end, label), ...]
print(f"Stabs: {features.stab_times}")   # Beat-sync points
print(f"Bass: {features.bass_envelope}") # Energy curve (20-120 Hz)
print(f"Energy: {features.energy_profile}")  # Full track energy
print(f"Genre: {features.genre}")        # From ID3 tags
print(f"Mood: {features.mood}")          # From ID3 tags
print(f"Spectral: {features.spectral_centroid}")  # Brightness curve
```

### Semantic Matching

Each clip gets a **69-dimensional vector**:
- Color histogram (64 dims)
- Motion intensity (1 dim)
- Brightness (1 dim)
- Saturation (1 dim)
- Duration (1 dim)

Matching scores clips to audio context using **cosine similarity**.

---

## 📈 Performance

| Metric | Value |
|--------|-------|
| Single Video Generation | 5-15 min (30 sec song) |
| Batch Processing | Linear (sequential) |
| Clip Pool Analysis | ~2 sec per clip (cached) |
| FFmpeg Encoding | 0.5-2x realtime (CRF=18) |

**Optimization Tips:**
- Use lower CRF for faster encoding (lower quality)
- Pre-compute clip vectors (auto-cached)
- Sequential processing is most stable

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| "No clips found" | Check directory path, verify `.mp4`/`.mov`/`.avi` files |
| "FFmpeg not found" | Add FFmpeg to PATH or install via package manager |
| Black bars appearing | Use `--no-transitions` or check clip aspect ratios |
| Batch resume not working | Ensure `.batch_checkpoint.json` exists, no `--no-resume` |
| Audio/video sync issues | Check FFmpeg version, try re-encoding input |

---

## 📚 API Examples

### Using EnhancedClipPool

```python
from enhanced_clip_pool import EnhancedClipPool

pool = EnhancedClipPool("./clips", cache_vectors=True)

clip = pool.select_best_clip(
    duration=10.0,
    audio_context={"energy": 0.8},
    mood_vector=mood_embedding,
    avoid_reuse=True
)
```

### Using Transitions

```python
from transitions import TransitionEffects

cmd = TransitionEffects.crossfade(
    "clip1.mp4", "clip2.mp4", "output.mp4",
    duration=0.5, curve="smooth"
)
import subprocess
subprocess.run(cmd)
```

### Batch Processing

```python
from batch_processor import BatchProcessor

processor = BatchProcessor(
    songs_dir="./songs",
    clips_dir="./clips",
    output_dir="./videos"
)

summary = processor.process_batch()
processor.save_report()

print(f"Success: {summary['success_rate']:.1f}%")
```

---

## 📄 Output Files

```
output/
├── song_title.mp4              # Final video (version 1)
├── song_title_v2.mp4           # Auto-versioned if exists
├── seg_00_trimmed.mp4          # Intermediate segments
├── seg_00_fx.mp4               # With effects applied
├── batch_processing.log        # Detailed log (batch mode)
├── batch_report.txt            # Summary report
└── .batch_checkpoint.json      # Resumption state
```

---

## 🤝 Contributing

Improvements welcome! Areas for contribution:
- Additional preset effects
- Better section detection algorithms
- UI/dashboard for monitoring
- GPU acceleration for encoding
- Support for more video formats

---

## 📖 Documentation

- **INSTALLATION_GUIDE.md** - Detailed setup & troubleshooting
- **Inline code comments** - Comprehensive docstrings
- **presets.json** - Effect configuration reference

---

## 🎯 Roadmap

- [ ] Real-time preview mode
- [ ] Web UI for batch management
- [ ] GPU encoding support
- [ ] Multi-language metadata support
- [ ] Custom transition creation tools
- [ ] Machine learning clip scoring

---

## 📜 License

Open source - feel free to fork and modify!

---

## 🎓 Credits

- Inspired by music video techniques from:
  - Michel Gondry (mechanical/playful)
  - Chris Cunningham (industrial/glitch)
  - Spike Jonze (organic/handheld)
  - And 7 other visionary directors

- Built with:
  - FFmpeg (video processing)
  - Librosa (audio analysis)
  - OpenCV (computer vision)
  - NumPy/SciPy (numeric computing)

---

**Ready to make music videos?** 🚀

```bash
python director_enhanced.py your_song.mp3 ./your_clips -n result.mp4
```
