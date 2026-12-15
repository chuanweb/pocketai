/* PocketAI core: Telex Vietnamese input method. Pure, freestanding, host-testable.
 * The keyboard only delivers ASCII, so Vietnamese text is typed as Telex (aa->a^, aw->a(, ow->o+, dd->d-bar, tones s f r x j, z clears)
 * and converted to UTF-8 here. Typing the tone/mark key twice undoes it ("ass" -> "as"). Tone placement is the classic style (hòa, thủy), the usual default of Vietnamese keyboards. */
#ifndef POCKETAI_TELEX_H
#define POCKETAI_TELEX_H
#include <stddef.h>

/* Converts the typed ASCII `in` (n bytes) to UTF-8 in `out` (cap bytes, NUL-terminated). Bytes >= 0x80 in the input are copied through
 * unchanged (already-UTF-8 text). Returns the number of bytes written (without the NUL); output is truncated at a character boundary if it does not fit. */
size_t telex_convert(const char *in, size_t n, char *out, size_t cap);

/* Number of Unicode code points in a UTF-8 string (what the cursor has to move over when erasing). */
size_t utf8_count(const char *s);
#endif
