// Golden harness for the C# port of LiteRT-LM's stb image path: decodes an image with stb_image (as
// StbImagePreprocessor::Preprocess does) and resizes it with stbir_resize(..., STBIR_TYPE_UINT8_SRGB, STBIR_EDGE_CLAMP,
// STBIR_FILTER_CATMULLROM) (as ResizeSrgbUint8 does).
// It also reads image headers with stbi_info_from_memory (as StbImagePreprocessor::GetResizedImageSize does).
// Usage: harness decode <image> <desired_channels> <out.raw>        -> prints "w h channels"
//        harness info <image>                                       -> prints "w h channels" (or "error <reason>")
//        harness resize <in.raw> <w> <h> <channels> <ow> <oh> <out.raw>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char* read_file(const char* p, long* n) {
  FILE* f = fopen(p, "rb"); if (!f) return NULL;
  fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char* b = malloc(*n); fread(b, 1, *n, f); fclose(f); return b;
}

int main(int argc, char** argv) {
  if (argc >= 5 && strcmp(argv[1], "decode") == 0) {
    long n; unsigned char* data = read_file(argv[2], &n);
    int w, h, c, desired = atoi(argv[3]);
    unsigned char* px = stbi_load_from_memory(data, (int)n, &w, &h, &c, desired);
    if (!px) { printf("error %s\n", stbi_failure_reason()); return 0; }
    FILE* f = fopen(argv[4], "wb"); fwrite(px, 1, (size_t)w * h * (desired ? desired : c), f); fclose(f);
    printf("%d %d %d\n", w, h, c);
    return 0;
  }
  if (argc >= 3 && strcmp(argv[1], "info") == 0) {
    long n; unsigned char* data = read_file(argv[2], &n);
    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(data, (int)n, &w, &h, &c)) { printf("error %s\n", stbi_failure_reason()); return 0; }
    printf("%d %d %d\n", w, h, c);
    return 0;
  }
  if (argc >= 9 && strcmp(argv[1], "resize") == 0) {
    long n; unsigned char* in = read_file(argv[2], &n);
    int w = atoi(argv[3]), h = atoi(argv[4]), c = atoi(argv[5]), ow = atoi(argv[6]), oh = atoi(argv[7]);
    unsigned char* out = malloc((size_t)ow * oh * c);
    if (!stbir_resize(in, w, h, 0, out, ow, oh, 0, (stbir_pixel_layout)c, STBIR_TYPE_UINT8_SRGB, STBIR_EDGE_CLAMP, STBIR_FILTER_CATMULLROM)) { printf("error\n"); return 0; }
    FILE* f = fopen(argv[8], "wb"); fwrite(out, 1, (size_t)ow * oh * c, f); fclose(f);
    printf("ok\n");
    return 0;
  }
  return 2;
}
