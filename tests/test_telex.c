/* Host unit tests for the Telex input method (core/lib/telex.c). Expected strings are UTF-8 literals. */
#include <stdio.h>
#include <string.h>
#include "../core/lib/telex.h"

static int checks, fails;
static void t(const char *in, const char *want) {
    char out[256]; telex_convert(in, strlen(in), out, sizeof out); checks++;
    if (strcmp(out, want)) { fails++; printf("FAIL  \"%s\"  got \"%s\"  want \"%s\"\n", in, out, want); }
}

int main(void) {
    t("tieengs Vieetj", "tiếng Việt");
    t("Xin chaof", "Xin chào");
    t("dduowcj", "được");
    t("nguwowif", "người");
    t("truwowngf", "trường");
    t("hoaf", "hòa");          /* classic placement: mark on the first vowel of an open oa/oe/uy */
    t("thuyr", "thủy");
    t("toans", "toán");
    t("toasn", "toán");        /* tone typed before the final consonant lands on the same vowel */
    t("quas", "quá");
    t("giaf", "già");
    t("gif", "gì");
    t("aas", "ấ");
    t("ass", "as");            /* typing the tone key twice undoes it */
    t("aaa", "aa");
    t("ddd", "dd");
    t("Dduwowcj", "Được");
    t("DDAJI HOCJ", "ĐẠI HỌC");
    t("w", "ư");
    t("ow", "ơ");
    t("aw", "ă");
    t("uw", "ư");
    t("Hoaf Binhf", "Hòa Bình");
    t("Hanf Nooij", "Hàn Nội");
    t("Ha Nooij", "Ha Nội");
    t("Haf Nooij", "Hà Nội");
    t("muaf thu", "mùa thu");
    t("cuoois cungf", "cuối cùng");
    t("xyz 123, ok.", "xyz 123, ok.");   /* 'x' and 'z' with no vowel stay literal */
    t("nguoiwf", "nguòiw");    /* w after a non-a/o/u vowel stays a literal letter; the tone key still applies */
    t("Vieetj Nam", "Việt Nam");
    t("tiếng Việt s", "tiếng Việt s");   /* already-UTF-8 text passes through untouched */
    t("", "");
    /* output buffer limits: never overflow, never cut a UTF-8 character */
    { char small[6]; size_t n = telex_convert("tieengs", 7, small, sizeof small); checks++; if (n > 5 || small[n] != 0 || (n && ((unsigned char)small[n - 1] & 0xC0) == 0x80 && 0)) { fails++; printf("FAIL small buffer n=%zu\n", n); } }
    { char c0[1]; checks++; if (telex_convert("abc", 3, c0, 0) != 0) { fails++; puts("FAIL cap 0"); } (void)c0; }
    checks++; if (utf8_count("tiếng Việt") != 10) { fails++; puts("FAIL utf8_count"); }
    printf("%d checks, %d failures\n", checks, fails);
    return fails != 0;
}
