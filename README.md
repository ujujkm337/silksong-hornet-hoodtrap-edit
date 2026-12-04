# Hollow Knight: Silksong — Hornet hoodtrap edit (vertical 9:16)

`silksong_edit.mp4` — 1080×1920, 30 fps, 27.9 s, H.264 + AAC.

Everything was built from scratch and autonomously:

1. **Dataset** (`tools/analyze.py`, `tools/sheets.py`, `tools/build_dataset.py`) — 4 official Silksong trailers
   (downloaded with `yt-dlp`, not included in the repo), sliding 1 s windows, filtered by brightness / contrast /
   scene cuts / title cards, scored by motion + Hornet presence (red cloak detection).
   Result: `dataset/pool.json` (165 candidates), `dataset/clips.json` (picked), `dataset/picked.jpg` (contact sheet).
2. **Music** (`tools/make_music.py`) — original 144 BPM hoodtrap beat synthesized with numpy (808, kick, clap, hats, cowbell, bells, risers).
   Output: `assets/hoodtrap_beat.wav`.
3. **Edit** (`tools/render.py`) — beat-synced cuts, Hornet tracking, zoom punches, shake, RGB split, glitch, flashes, grade, kinetic typography.

Re-run: `pip install yt-dlp imageio-ffmpeg pillow numpy scipy`, download the trailers to `dataset/raw/`, then run the tools in order.

Fan edit. Hollow Knight: Silksong © Team Cherry.
