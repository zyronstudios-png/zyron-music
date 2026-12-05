# Zyron Music

A Y2K chrome music player that installs on your phone and works offline. Swipe through playlists as 3D CD cases, spin the disc to scrub, lift a chorus out of a song with one press, and split any song into vocals, drums, bass, keys and guitar, all on the device.

**Live app:** https://zyronstudios-png.github.io/zyron-music/ (after GitHub Pages is switched on)

## What it does

| Feature | How it works |
|---|---|
| **CD rack** | Playlists are jewel cases in a 3D cover flow. Tap the middle case to open it and play. Custom cover art per disc. |
| **CD singles** | One-off songs live on a shelf as mini discs, each with its own cover. |
| **Disc controller** | The big disc is the transport: tap to play or pause, spin to scrub, flick left or right to skip. |
| **Song map** | Every song is analysed on the device: tempo, beat grid and sections (intro, verse, chorus, bridge, outro). Tap a part to jump to it. |
| **Chops** | Hold any part of the song map to lift it into your Pocket. Edges snap to the beat. Loop it, trim it, export it as WAV. |
| **Chains** | Line chops up (even from different songs) and play them back to back, or export the chain. |
| **Layers** | On-device AI stem separation. Phones and 4 GB devices use the light splitter: 4 layers (vocals, drums, bass, the rest; Spleeter 4-stem, ~80 MB downloaded once) or a quick vocals + music split (bundled, ~40 MB). Bigger devices can split into 6 layers (HTDemucs: vocals, drums, bass, keys, guitar, the rest). Tap a layer to mute it, hold to hear it alone. Chops keep their own layer mix. |

Songs are added as files (MP3, M4A, FLAC, WAV, OGG). Nothing is uploaded: songs, covers, analysis, layers and chops are stored in the browser's IndexedDB on that device.

## How it's built

- Plain HTML, CSS and JavaScript. No build step, no backend.
- `analyze.js`: Web Worker. Spectral-flux onset envelope, tempo by weighted autocorrelation, dynamic-programming beat tracking, beat-synchronous chroma and timbre, section boundaries from Serra-style structure features (delay embedding, mutual nearest neighbours, lag matrix), repetition clustering and chorus selection by repetition and energy.
- `stems.js`: module Web Worker running [HTDemucs 6-stem](https://github.com/facebookresearch/demucs) through [ONNX Runtime Web](https://onnxruntime.ai/) (WebGPU when available, WebAssembly otherwise). Model: `StemSplitio/htdemucs-6s-onnx` (fp16 weights, about 75 MB, downloaded once and cached). Overlap-add over 7.8 s segments; stems are stored as mono 32 kHz.
- `light.js` + `spleeter-core.js`: light splitter for phones. Spleeter U-Nets (ONNX, fp16 weights): 2-stem bundled in `vendor/spleeter/`, 4-stem from `Best-Practice/spleeter-4stems-onnx`. 4096-point STFT with hop 1024 in plain JavaScript, soft masks (power 2), 512-frame blocks with a rolling 16-bit output, so memory stays flat. The 2-stem output matches the sherpa-onnx reference (correlation 0.98 vocals, 0.998 music on a test mix). Peak page memory about 0.83 GB for a 3.5-minute song. Layers are saved at 44.1 kHz; above 11 kHz each layer follows its share of the 9.6–11 kHz band, so cymbals and hats stay with the drums.
- Layer playback: with every layer on, the untouched original plays. With anything muted, only the layers that are on play (mono layers subtracted from a stereo original would leave reverb and panned parts behind).
- `sw.js`: offline app shell, newest version whenever online, and COOP/COEP headers so the splitter can use multiple CPU threads.

## Streaming services

Apple Music, Spotify and YouTube Music can only be connected for **playback**:

- **Spotify:** new apps are limited to 5 users and Premium accounts until Spotify grants extended access, which requires a registered business with 250,000 monthly active users. Spotify's developer policy forbids remixing or overlapping its content.
- **Apple Music:** full playback for subscribers through MusicKit on the Web with an Apple Developer Program membership.
- **YouTube Music:** no official API. The YouTube embedded player is allowed, but it must stay visible, can't play in the background, and its audio can't be separated or modified.

All three stream DRM-protected audio, so chops and layers only work on song files the user owns.

## Roadmap

- [ ] Apple Music playback (MusicKit on the Web)
- [ ] YouTube embedded playback
- [ ] Spotify playback (development mode, then partner application)
- [ ] Rename and recolour chops
- [ ] Tempo-matched chains (time-stretch chops to one BPM)
- [ ] Keep the screen awake and resume splits after the app is closed

## Credits and licences

- ONNX Runtime Web: MIT (`vendor/ort/`)
- Demucs / HTDemucs: MIT, Meta AI Research. ONNX export by StemSplitio.
- Spleeter: MIT, Deezer Research. 2-stem ONNX export by sherpa-onnx (Apache-2.0) (`vendor/spleeter/`); 4-stem ONNX export by Best-Practice (Apache-2.0), downloaded at runtime.
- Fonts: Metal Mania, Chakra Petch, Share Tech Mono (SIL Open Font License), bundled in `fonts.css`.
