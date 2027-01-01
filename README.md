# NEC-Nilla-s-Efficient-Codec
NEC is a new audio codec aimed at beating all commercial audio codecs in quality at higher bitrates and efficiency at lower bitrates.

1. Classic NEC (efficiency-focused at lower bitrates)
The main focus of NEC (and the main mode) is to be more efficient than Opus and xHE-AAC, at low bitrates.
2. HQ (precision-focused at higher bitrates)
HQ mode (currently in development, not the best) is made for 128-512kbps (more like 256-512kbps right now) with very high quality.
3. Lossless (bit-exact, smaller than FLAC)
Lossless mode, made for bit-exact files while being smaller than FLAC. Slow, but consistently about 5% smaller than FLAC.

The foobar2000 extension currently does not fast decode for HQ and Lossless files, therefore seeking will be very slow.
