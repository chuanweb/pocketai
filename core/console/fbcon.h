/* PocketAI core: framebuffer text console (GOP linear framebuffer + embedded Unicode bitmap font incl. Vietnamese).
 * The firmware text console only has a Latin-1-ish font, so Vietnamese would show as boxes; this draws the glyphs itself.
 * Freestanding. Draws into a shadow copy (cheap scrolling, never reads video memory) and the real framebuffer. */
#ifndef POCKETAI_FBCON_H
#define POCKETAI_FBCON_H
#include <stdint.h>
#include <stddef.h>

typedef struct { uint32_t lo, hi; int first; } fb_span_t;
extern const int FB_FONT_W, FB_FONT_H, FB_FONT_N, FB_FONT_SPANS;
extern const fb_span_t FB_FONT_SPAN[];
extern const unsigned char FB_FONT_DATA[];            /* FB_FONT_N glyphs, FB_FONT_W*FB_FONT_H alpha bytes each */

/* fb: framebuffer base, stride in pixels, bgr: 1 = byte order B,G,R (UEFI PixelBlueGreenRedReserved8BitPerColor), 0 = R,G,B.
 * shadow: caller-provided buffer of at least stride*height*4 bytes. Returns 0 on success. */
int  fbcon_init(void *fb, uint32_t width, uint32_t height, uint32_t stride, int bgr, void *shadow);
int  fbcon_active(void);
void fbcon_putc(uint32_t cp);                         /* '\n' next line, '\r' column 0, '\b' one left, '\t' 8-column stops */
void fbcon_setattr(unsigned attr);                    /* EFI text attribute: low nibble = foreground colour, bits 4-6 = background */
void fbcon_clear(void);
void fbcon_cursor(int on);                            /* block cursor at the insertion point */
int  fbcon_glyph_index(uint32_t cp);                  /* index into FB_FONT_DATA or -1 (exposed for tests) */
void fbcon_size(int *cols, int *rows);
#endif
