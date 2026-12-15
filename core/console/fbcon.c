#include "fbcon.h"

static struct {
    uint32_t *fb, *sh; uint32_t w, h, stride; int bgr, on;
    int cols, rows, cx, cy; uint32_t fg, bg; int cursor;
} C;

static const uint8_t PAL[16][3] = {
    {0, 0, 0}, {0, 0, 170}, {0, 170, 0}, {0, 170, 170}, {170, 0, 0}, {170, 0, 170}, {170, 85, 0}, {204, 204, 204},
    {102, 102, 102}, {85, 85, 255}, {85, 255, 85}, {85, 255, 255}, {255, 85, 85}, {255, 85, 255}, {255, 255, 85}, {255, 255, 255} };

static uint32_t pack(int r, int g, int b) { return C.bgr ? ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b : ((uint32_t)b << 16) | ((uint32_t)g << 8) | (uint32_t)r; }
static uint32_t col(int i) { return pack(PAL[i & 15][0], PAL[i & 15][1], PAL[i & 15][2]); }

static void put_px(uint32_t x, uint32_t y, uint32_t v) { C.sh[(size_t)y * C.stride + x] = v; C.fb[(size_t)y * C.stride + x] = v; }

/* alpha blend of fg over bg per channel; the channel order does not matter because both are packed the same way and the mix is per byte */
static uint32_t mix(uint32_t bg, uint32_t fg, unsigned a) {
    if (a == 0) return bg; if (a >= 255) return fg;
    uint32_t o = 0;
    for (int s = 0; s < 24; s += 8) { unsigned b = (bg >> s) & 255, f = (fg >> s) & 255; o |= ((b * (255 - a) + f * a + 127) / 255) << s; }
    return o;
}

int fbcon_glyph_index(uint32_t cp) {
    for (int i = 0; i < FB_FONT_SPANS; i++) if (cp >= FB_FONT_SPAN[i].lo && cp <= FB_FONT_SPAN[i].hi) return FB_FONT_SPAN[i].first + (int)(cp - FB_FONT_SPAN[i].lo);
    return -1;
}

static void draw_cell(int cx, int cy, uint32_t cp, uint32_t fg, uint32_t bg) {
    int gi = fbcon_glyph_index(cp); if (gi < 0) gi = fbcon_glyph_index('?');
    const unsigned char *g = gi >= 0 ? FB_FONT_DATA + (size_t)gi * (size_t)(FB_FONT_W * FB_FONT_H) : 0;
    uint32_t x0 = (uint32_t)cx * (uint32_t)FB_FONT_W, y0 = (uint32_t)cy * (uint32_t)FB_FONT_H;
    for (int y = 0; y < FB_FONT_H; y++) for (int x = 0; x < FB_FONT_W; x++) put_px(x0 + (uint32_t)x, y0 + (uint32_t)y, mix(bg, fg, g ? g[y * FB_FONT_W + x] : 0));
}

static void flush_rows(int y0, int y1) {                           /* copy shadow -> framebuffer for pixel rows [y0,y1) */
    for (int y = y0; y < y1; y++) { uint32_t *s = C.sh + (size_t)y * C.stride, *d = C.fb + (size_t)y * C.stride; for (uint32_t x = 0; x < C.w; x++) d[x] = s[x]; }
}

static void invert_cell(void) {
    uint32_t x0 = (uint32_t)C.cx * (uint32_t)FB_FONT_W, y0 = (uint32_t)C.cy * (uint32_t)FB_FONT_H;
    for (int y = 0; y < FB_FONT_H; y++) for (int x = 0; x < FB_FONT_W; x++) { size_t i = (size_t)(y0 + (uint32_t)y) * C.stride + x0 + (uint32_t)x; C.fb[i] = ~C.sh[i] & 0x00FFFFFFu; }
}

int fbcon_init(void *fb, uint32_t width, uint32_t height, uint32_t stride, int bgr, void *shadow) {
    if (!fb || !shadow || !width || !height || stride < width || width < (uint32_t)FB_FONT_W * 20 || height < (uint32_t)FB_FONT_H * 5) return -1;
    C.fb = fb; C.sh = shadow; C.w = width; C.h = height; C.stride = stride; C.bgr = bgr;
    C.cols = (int)(width / (uint32_t)FB_FONT_W); C.rows = (int)(height / (uint32_t)FB_FONT_H);
    C.fg = col(7); C.bg = col(0); C.cx = C.cy = 0; C.cursor = 0; C.on = 1;
    fbcon_clear(); return 0;
}
int fbcon_active(void) { return C.on; }
void fbcon_size(int *cols, int *rows) { *cols = C.cols; *rows = C.rows; }

void fbcon_setattr(unsigned a) { if (!C.on) return; C.fg = col((int)(a & 15)); C.bg = col((int)((a >> 4) & 7)); }

void fbcon_clear(void) {
    if (!C.on) return;
    uint32_t bg = C.bg;
    for (uint32_t y = 0; y < C.h; y++) for (uint32_t x = 0; x < C.w; x++) put_px(x, y, bg);
    C.cx = C.cy = 0; C.cursor = 0;
}

void fbcon_cursor(int on) {
    if (!C.on || on == C.cursor) return;
    C.cursor = on;
    if (on) invert_cell(); else { /* redraw the cell from the shadow */
        uint32_t x0 = (uint32_t)C.cx * (uint32_t)FB_FONT_W, y0 = (uint32_t)C.cy * (uint32_t)FB_FONT_H;
        for (int y = 0; y < FB_FONT_H; y++) for (int x = 0; x < FB_FONT_W; x++) { size_t i = (size_t)(y0 + (uint32_t)y) * C.stride + x0 + (uint32_t)x; C.fb[i] = C.sh[i]; }
    }
}

static void scroll_up(void) {
    uint32_t rowpx = (uint32_t)FB_FONT_H, used = (uint32_t)C.rows * rowpx;
    for (uint32_t y = 0; y + rowpx < used; y++) { uint32_t *d = C.sh + (size_t)y * C.stride, *s = C.sh + (size_t)(y + rowpx) * C.stride; for (uint32_t x = 0; x < C.w; x++) d[x] = s[x]; }
    for (uint32_t y = used - rowpx; y < used; y++) for (uint32_t x = 0; x < C.w; x++) C.sh[(size_t)y * C.stride + x] = C.bg;
    flush_rows(0, (int)used);
}

static void newline(void) { C.cx = 0; if (++C.cy >= C.rows) { C.cy = C.rows - 1; scroll_up(); } }

void fbcon_putc(uint32_t cp) {
    if (!C.on) return;
    int was = C.cursor; if (was) fbcon_cursor(0);
    if (cp == '\n') newline();
    else if (cp == '\r') C.cx = 0;
    else if (cp == '\b') { if (C.cx > 0) C.cx--; }
    else if (cp == '\t') { int n = 8 - (C.cx & 7); while (n--) fbcon_putc(' '); }
    else {
        if (C.cx >= C.cols) newline();
        draw_cell(C.cx, C.cy, cp, C.fg, C.bg); C.cx++;
    }
    if (was) fbcon_cursor(1);
}
