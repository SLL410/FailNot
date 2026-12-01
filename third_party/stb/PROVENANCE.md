# Third-Party Provenance: stb_image.h

- Upstream project: Sean Barrett's stb (`https://github.com/nothings/stb`)
- Component: `stb_image.h` v2.32
- License: Dual MIT / Public Domain (Unlicense) (see `LICENSE` and footer of `stb_image.h`)
- Source copy: Copied verbatim from pinned local checkout `vendor/llama.cpp/vendor/stb/stb_image.h`
- Source repository revision: `054a1babf3f57074b0f63f415fc34bdf13435a64`
- SHA-256 (`stb_image.h`): `deb4f18c9ca21b751a1323019031c94c0bf5ca1d2929ef5913cc56f00aab6e91`
- Usage: Compiled exclusively into `src/image.cpp` with `STBI_NO_STDIO`, `STBI_ONLY_PNG`, `STBI_ONLY_JPEG`, `STBI_ONLY_BMP` for zero-external-dependency decoding of PNG/JPEG/BMP image buffers with pre-decode dimension/pixel bounds checks.
